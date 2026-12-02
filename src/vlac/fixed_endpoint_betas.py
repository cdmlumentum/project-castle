"""Direct endpoint beta diagnostic for specified widths; no endpoint search."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np

from .block_io import digest, write_json
from .config import load_config
from .endpoint import EndpointSearchResult
from .endpoint_constraints import endpoint_constraint_report
from .endpoint_diagnostics import plot_endpoint_betas, export_mode_profiles, profile_packet
from .geometry import make_geometry, rectangles_for_cross_section, component_enabled
from .materials import build_material_bank, material_report
from .progress import ProgressReporter
from .runtime import output_attempt
from .spectral import design_wavelengths


def plot_input_upper_modes(output, profiles, width_m, isolated_reference='retained_slabs_v1'):
    """Show both states without a fresh solve; retain the full field of view."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    selected = [p for p in profiles if p['end']=='input' and p['guide']=='upper']
    fig, axes = plt.subplots(len(selected),2,figsize=(12,4*len(selected)),squeeze=False,
                             constrained_layout=True)
    try:
        for row,p in enumerate(selected):
            x,y = np.asarray(p['x_m'])*1e6,np.asarray(p['y_m'])*1e6
            mode,g = p['mode'],p['geometry']
            intensity = np.abs(mode['ex'])**2+np.abs(mode['ey'])**2
            intensity /= max(float(intensity.max()),1e-300)
            xc=g['d_c2c_m']*1e6
            upper_y=(g['h_wg_m']+g['h_gap_m'])*1e6
            outlines=[(upper_y,g['h_rib_m']*1e6,x[-1]-x[0],0),
                (upper_y+g['h_rib_m']*1e6,(g['h_wg_m']-g['h_rib_m'])*1e6,width_m*1e6,xc)]
            if component_enabled('lower_slab',True,False,isolated_reference):
                outlines.insert(0,(0,g['h_rib_m']*1e6,x[-1]-x[0],0))
            for col,ax in enumerate(axes[row]):
                image=ax.pcolormesh(x,y,intensity.T,shading='auto',cmap='inferno',vmin=0,vmax=1,rasterized=True)
                for bottom,height,width,center in outlines:
                    ax.add_patch(Rectangle((center-width/2,bottom),width,height,
                        fill=False,edgecolor='#7ce7ff',linewidth=.9))
                ax.axhline(-g['box_thickness_m']*1e6,color='white',ls='--',lw=.7)
                ax.set(xlabel='x (um)',ylabel='y (um)',
                    title=f"{p['state'].capitalize()} | "+('Full isolated domain' if col==0 else 'Upper-guide detail'))
                if col==1: ax.set(xlim=(xc-3,xc+3),ylim=(upper_y-.8,upper_y+2.2))
                fig.colorbar(image,ax=ax,label='Relative transverse intensity')
            neff=complex(mode['neff'])
            axes[row,0].text(.02,.98,f"neff = {neff.real:.9f} {neff.imag:+.3e}i\n"
                f"TE fraction = {mode['te_fraction']:.4f}; core fraction = {mode['core_fraction']:.4f}",
                transform=axes[row,0].transAxes,va='top',color='white',fontsize=9)
        wave_label=', '.join(f'{w*1e9:g}' for w in sorted({p['wavelength_m'] for p in selected}))
        fig.suptitle(f"Upper guide, width {width_m*1e6:g} um | {wave_label} nm\n"
            "Selected isolated modes: |Ex|^2 + |Ey|^2, each scaled to its peak; resampled tracking fields")
        for suffix in ('png','pdf'):
            fig.savefig(Path(output)/f'input_upper_mode_profiles.{suffix}',dpi=180)
    finally:
        plt.close(fig)


def run(config, output, input_width_m, output_width_m, *, backend_factory=None):
    from .cli import _backend
    backend_factory = backend_factory or _backend
    config.validate()
    for width in (input_width_m,output_width_m):
        if not config.geometry.w1_min_m <= width <= config.geometry.w1_max_m:
            raise ValueError('Specified endpoint width lies outside configured bounds')
    bank = build_material_bank(config)
    waves = design_wavelengths(config)
    with output_attempt(output,'vlac endpoint-betas fixed_widths_v1') as out:
        progress = ProgressReporter('vlac endpoint-betas',out)
        began = time.monotonic()
        try:
            records, profiles, material_checks = [], [], {}
            with backend_factory(config,cache_path=out/'cache/native_fde_cache.sqlite',progress=progress) as backend:
                backend.preflight(float(waves[0]))
                progress.start_stage('Fixed endpoint isolated-mode calculations',total=8*len(waves),unit='guide/state/end/wavelength cases')
                for wavelength in waves:
                    for state in ('cross','bar'):
                        liquid = bank.liquid_cross if state=='cross' else bank.liquid_bar
                        for end,width,offset in [('input',input_width_m,config.geometry.d_c2c_input_m),
                                                 ('output',output_width_m,config.geometry.d_c2c_output_m)]:
                            geometry = make_geometry(config.geometry,w1_m=width,
                                h_rib_m=config.geometry.h_rib_candidates_m[0],h_gap_m=config.geometry.h_gap_candidates_m[0],
                                d_c2c_m=offset,state=state,liquid_index=float(liquid.index(wavelength)))
                            row = {'state':state,'end':end,'wavelength_m':float(wavelength),'w1_m':width,'d_c2c_m':offset}
                            for guide in ('upper','lower'):
                                mode,overlap = backend.solve_isolated_mode(geometry,float(wavelength),guide=guide,
                                    reference=None,compact_x=config.solver.endpoint_compact_x,use_cache=True)
                                beta = 2*np.pi*mode.neff/wavelength
                                row.update({f'beta_{guide}_real_rad_per_m':float(beta.real),
                                    f'beta_{guide}_imag_rad_per_m':float(beta.imag),
                                    f'neff_{guide}_real':float(mode.neff.real),f'neff_{guide}_imag':float(mode.neff.imag),
                                    f'{guide}_identity':mode.identity,f'{guide}_te_fraction':mode.te_fraction,
                                    f'{guide}_core_fraction':mode.core_fraction})
                                profiles.append(profile_packet(backend,mode,geometry,wavelength,guide,end))
                                progress.update(len(profiles),detail=f'{state} {end} {guide}')
                            row['delta_beta_real_rad_per_m'] = row['beta_upper_real_rad_per_m']-row['beta_lower_real_rad_per_m']
                            row['delta_beta_imag_rad_per_m'] = row['beta_upper_imag_rad_per_m']-row['beta_lower_imag_rad_per_m']
                            records.append(row)
                progress.finish_stage()
                calls = backend._budget().solves
                layout = [asdict(r) for r in rectangles_for_cross_section(geometry,
                    x_span_m=backend.x_span_m,y_min_m=backend.y_min_m,y_max_m=backend.y_max_m)]
                if getattr(backend,'_session',None) is not None:
                    # Read back installed optical constants; no extra eigensolve.
                    models = [bank.silica,bank.sin]
                    if bank.substrate_present:
                        models += [bank.spacer,bank.silicon]
                    for model in models:
                        value = complex(np.asarray(backend.session.getindex(model.name,299792458./float(waves[0]))).squeeze())
                        expected = complex(model.index(float(waves[0])))
                        if not np.isclose(value,expected,rtol=0,atol=1e-10):
                            raise ValueError(f'Installed material differs from specified reference: {model.name}')
                        material_checks[model.name] = {'requested_index':expected,'installed_index':value}
                    backend.session.save(str(out/'endpoint_last_isolated.lms'))
            endpoint = EndpointSearchResult(config.geometry.h_gap_candidates_m[0],config.geometry.h_rib_candidates_m[0],
                input_width_m,output_width_m,min(abs(r['delta_beta_real_rad_per_m']) for r in records),
                waves,records,[],False,[],{'compact_x':config.solver.endpoint_compact_x},search_method='fixed_widths_diagnostic_v1')
            constraints = endpoint_constraint_report(records,config.endpoint_search)
            plot_endpoint_betas(out,config,endpoint)
            profile_index = export_mode_profiles(out,profiles,endpoint)
            plot_input_upper_modes(out,profiles,input_width_m,config.solver.isolated_reference)
            from .export import _write_csv
            _write_csv(out/'endpoint_detunings.csv',list(records[0]),records)
            report = {'format':'vlac_fixed_endpoint_betas_v1','schema_version':1,'status':'complete',
                'execution_completed':True,'endpoint_search_performed':False,'block1_handoff_published':False,
                'scope':'Direct isolated endpoint propagation constants; connecting lines are illustrative linear interpolation only.',
                'input_width_m':input_width_m,'output_width_m':output_width_m,'length_m':config.device.length_m,
                'wavelengths_m':waves.tolist(),'endpoint_records':records,'material_models':material_report(bank,waves),
                'installed_material_index_checks':material_checks,'layout_rectangles':layout,
                'mode_profile_index':profile_index,
                'mode_profile_representation':'Complex normalized Ex/Ey on the resampled tracking grid; not raw vector fields.',
                'endpoint_constraint_diagnostics':constraints,'fresh_charged_fde_calls':calls,
                'elapsed_seconds':time.monotonic()-began,'transverse_convergence_established':False,
                'physical_device_validated':False,'configuration':config.as_dict()}
            report['sha256'] = digest(report)
            write_json(out/'configuration.json',config.as_dict())
            write_json(out/'fixed_endpoint_betas_result.json',report)
            progress.finish()
        except BaseException as exc:
            progress.fail(exc)
            write_json(out/'fixed_endpoint_betas_failure.json',{'error_type':type(exc).__name__,'error':str(exc)})
            raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--input-width-um',type=float,required=True)
    parser.add_argument('--output-width-um',type=float,required=True)
    parser.add_argument('--max-solves',type=int,default=48)
    parser.add_argument('--max-seconds',type=float,default=1800)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    config = replace(config,execution=replace(config.execution,max_solves=args.max_solves,max_seconds=args.max_seconds))
    try:
        result = run(config,args.out,args.input_width_um*1e-6,args.output_width_um*1e-6)
    except Exception as exc:
        print(f'Fixed endpoint diagnostic stopped: {type(exc).__name__}: {exc}')
        return 2
    print(f"Fixed endpoint beta plot complete: {args.out}; {result['fresh_charged_fde_calls']} charged FDE calls")
    return 0
