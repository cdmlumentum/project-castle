"""Full-domain endpoint ratio targeting; a named alternative to maximin Block 1.

Focused mesh/domain evidence is deliberately not a Block 0 certificate. All
production coefficients still use the normal native backend and tracking.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np

from .block_io import write_json

METHOD = 'full_domain_endpoint_ratio_v1'


def ratio_metrics(kappa, delta_in, delta_out):
    """Keep the literal cross endpoint maximum distinct from Block 1 maximin D."""
    k, a, b = float(np.real(kappa)), float(np.real(delta_in)), float(np.real(delta_out))
    if not all(np.isfinite(v) for v in (k, a, b)) or k <= 0 or not a < 0 < b:
        raise ValueError('A positive real coupling and signed cross endpoints are required.')
    peak = max(abs(a), abs(b))
    return dict(ratio=k/peak, relative_ratio_error=abs(k/peak/.5-1),
                balance=2*abs(abs(a)-abs(b))/(abs(a)+abs(b)),
                objective=max(abs(a+2*k), abs(b-2*k))/(2*k),
                cross_peak_detuning_rad_per_m=peak)


def within_launch_tolerance(metrics):
    return bool(metrics['relative_ratio_error'] < .01)


def profile_config(config, profile):
    """Represent a tested uniform full profile without inventing a certificate."""
    g = config.geometry
    half = max(abs(v) for v in g.d_c2c_bounds_m)+max(g.w1_max_m,g.w1_lower_m)/2
    return replace(config,
        geometry=replace(g,domain_margin_x_m=profile.x_span_m/2-half,
                         domain_margin_top_m=profile.y_max_m-2*g.h_wg_m-g.h_gap_bounds_m[1]),
        solver=replace(config.solver,mesh_cells_x=profile.nx,mesh_cells_y=profile.ny,
                       domain_margin_y_bottom_m=-profile.y_min_m-g.box_thickness_m,
                       endpoint_compact_x=False,calibration=None))


class NumericalResolutionError(RuntimeError):
    pass


def focused_study(backend, config, out, seeds, phase_width, progress):
    from .block0 import (NativeEvaluator, base_profiles, comparison_grid,
                         compare_samples, domain_reference_profile)
    evaluator = NativeEvaluator(config,backend)
    base = base_profiles(config)['coupled']
    base = replace(base,**comparison_grid(config,base,'coupled'))
    cases = [dict(w1_m=w,d_c2c_m=d,wavelength_m=config.device.target_wavelength_m,
                  h_gap_m=config.geometry.h_gap_bounds_m[0],h_rib_m=config.geometry.h_rib_bounds_m[0],state='cross')
             for w,d in ((seeds[0],config.geometry.d_c2c_input_m),
                         (seeds[1],config.geometry.d_c2c_output_m),(phase_width,0.))]
    samples, history = {}, []
    report = dict(method='focused_full_domain_ratio_resolution_v1',scope='Three cross-state sections only; no Block 0 certificate',
                  cases=cases,comparisons=history,profiles={},passed=False)
    def save():
        report['charged_fde_calls']=backend._budget().solves
        write_json(out/'numerical_study.json',report)
    def sample(name,p):
        progress.note('Focused numerical profile '+name,force=True)
        values=[]
        for i,case in enumerate(cases):
            # The coupled sampler retains actual endpoint x positions. The
            # calibration isolated sampler recenters the upper guide and would
            # answer a different lattice-registration question here.
            v=evaluator('coupled',case,p)
            values.append(v)
            np.savez_compressed(out/f'numerical_{name}_{i}.npz',**v)
            progress.note(f'{name}: section {i+1}/3, delta={v["delta_beta"].real:.8g}',force=True)
        samples[name]=values
        m=ratio_metrics(values[2]['kappa'],values[0]['delta_beta'],values[1]['delta_beta'])
        report['profiles'][name]=dict(profile=asdict(p),metrics=m,
            coefficients=[{k:v[k] for k in ('neff','te','delta_beta','kappa','flag','actual_mesh') if k in v} for v in values])
        save()
        return p
    def compare(a,b):
        checks=[compare_samples(config,x,y) for x,y in zip(samples[a],samples[b])]
        change=abs(report['profiles'][a]['metrics']['ratio']-report['profiles'][b]['metrics']['ratio'])
        row=dict(actual=a,reference=b,checks=checks,absolute_ratio_change=change,
                 passed=all(c['passed'] for c in checks) and change < .00025)
        history.append(row); save()
        return row['passed']
    try:
        sample('base',base)
        sample('x2',replace(base,dx_m=base.dx_m/2))
        compare('base','x2')
        sample('y2',replace(base,dy_m=base.dy_m/2))
        compare('base','y2')
        previous=sample('xy2',replace(base,dx_m=base.dx_m/2,dy_m=base.dy_m/2))
        name='xy2'
        selected=None
        for factor in (4,8):
            finer=sample(f'xy{factor}',replace(base,dx_m=base.dx_m/factor,dy_m=base.dy_m/factor))
            if compare(name,f'xy{factor}'):
                selected=previous
                report['selected_mesh_profile']=name
                break
            previous,name=finer,f'xy{factor}'
        if selected is None:
            raise NumericalResolutionError('Focused mesh/ratio checks did not converge through 8x cell refinement. See numerical_study.json; no tolerances were relaxed.')
        # Each padding axis is varied independently on the selected lattice.
        # Preserve centered-x parity and y registration using the Block 0 helper.
        for axis in ('domain_x','domain_top','domain_bottom'):
            last=report['selected_mesh_profile']
            for factor in (1.25,1.5):
                key=f'{axis}_{factor}'
                sample(key,domain_reference_profile(config,selected,'coupled',axis,factor))
                if not compare(last,key):
                    raise NumericalResolutionError(f'Focused fixed-lattice {axis} check failed. No domain or tolerance bypass is permitted.')
                last=key
        report.update(passed=True,selected_profile=asdict(selected),
                      transverse_envelope_certificate_established=False,physical_validation_established=False)
        save()
        return profile_config(config,selected)
    finally:
        evaluator.close()


def refine_endpoints(backend,config,out,seeds,phase_width,progress):
    from .endpoint import EndpointSearchResult
    from .python_pso import EndpointEvaluator
    from .tracking import require_candidate
    from .endpoint_constraints import require_endpoint_constraints
    evaluator=EndpointEvaluator(backend,config,backend.bank)
    wave=config.device.target_wavelength_m
    values,modes={},{}
    trace=[]
    evaluator.precompute_lower()
    lower=evaluator.lower_mode('cross',wave)[0]
    def delta(w,offset=0.):
        w=float(w)
        key=(w,float(offset))
        if key in values:return values[key]
        same=[k for k in modes if k[1]==offset]
        ref=modes[min(same,key=lambda x:abs(x[0]-w))] if same else None
        geometry=evaluator.geometry(w,offset,'cross',wave)
        mode,overlap=backend.solve_isolated_mode(geometry,wave,guide='upper',reference=ref,compact_x=False)
        evaluator.check_mode(mode,overlap,ref,geometry,wave,'upper')
        modes[key]=mode
        values[key]=float((2*np.pi*(mode.neff-lower.neff)/wave).real)
        trace.append(dict(width_m=w,offset_m=offset,delta_beta_rad_per_m=values[key],tracking_overlap=overlap,mode_identity=mode.identity))
        write_json(out/'ratio_width_probes.json',trace)
        progress.note(f'Direct full-domain width {w*1e6:.9f} um, offset {offset*1e6:g} um: delta={values[key]:.8g}',force=True)
        return values[key]
    def bounded_target(center,target,half_range=10e-9,offset=0.):
        lo=max(config.geometry.w1_min_m,center-half_range)
        hi=min(config.geometry.w1_max_m,center+half_range)
        for w in np.linspace(lo,hi,9):delta(w,offset)
        # Numerical steps can defeat an inverse root. Select by optical residual,
        # and retain the actual best direct point, never an interpolated result.
        for _ in range(24):
            ordered=sorted(w for w,d in values if d==offset and lo<=w<=hi)
            candidates=[(abs(values[(w,offset)]-target),w) for w in ordered]
            best=min(candidates)[1]
            if abs(values[(best,offset)]-target) < max(abs(target)*.0002,1.):break
            brackets=[(b-a,a,b) for a,b in zip(ordered,ordered[1:])
                      if (values[(a,offset)]-target)*(values[(b,offset)]-target)<0 and b-a>1e-12]
            if not brackets:break
            _,a,b=min(brackets)
            delta((a+b)/2,offset)
        return min((abs(v-target),w) for (w,d),v in values.items() if d==offset and lo<=w<=hi)[1]
    phase=bounded_target(phase_width,0.,half_range=5e-9)
    coefficient,reference=backend._guarded_coefficients(evaluator.geometry(phase,0.,'cross',wave),wave,(),None,diagnostic=True)
    require_candidate(coefficient,config)
    if not reference.valid:raise ValueError('Rejected aligned coupling reference.')
    if not np.isclose(coefficient.delta_beta.real,delta(phase),rtol=1e-6,atol=1e-3):
        raise ValueError('Aligned extraction changed its isolated branch.')
    K=float(coefficient.kappa.real)
    if K<=0 or abs(coefficient.kappa.imag)>config.convergence.coefficient_atol_rad_per_m+config.convergence.coefficient_rtol*K:
        raise ValueError('Aligned complex coupling is ineligible for a real target.')
    wi=bounded_target(seeds[0],-2*K,offset=config.geometry.d_c2c_input_m)
    wo=bounded_target(seeds[1],2*K,offset=config.geometry.d_c2c_output_m)
    expected=[delta(wi,config.geometry.d_c2c_input_m),delta(wo,config.geometry.d_c2c_output_m)]
    evaluator.precompute_lower(use_cache=False)
    D,records=evaluator.evaluate((wi,wo),use_cache=False)
    require_endpoint_constraints(records,config.endpoint_search)
    cross=[next(r['delta_beta_real_rad_per_m'] for r in records if r['state']=='cross' and r['end']==end) for end in ('input','output')]
    if not np.allclose(cross,expected,rtol=1e-6,atol=1e-3):
        raise ValueError('Six fresh full-domain endpoint verification solves did not reproduce the search.')
    metrics=ratio_metrics(K,*cross)
    summary=dict(method=METHOD,phase_width_m=phase,phase_coefficients=asdict(coefficient),
        metrics=metrics,strict_target_met=.4995<=metrics['ratio']<=.5005 and metrics['balance']<.001,
        ratio_launch_gate_passed=within_launch_tolerance(metrics),fresh_verification_solves=evaluator.fresh_verification_solves,
        width_probe_count=len(trace),full_domain=True,compact_endpoint_records_used=False,
        endpoint_bar_checks='Existing constraints and guided mode gates; separate lower liquid states',
        width_search_scope='Independent +/-10 nm local brackets; 9 initial points and at most 24 direct bisections; retain best residual across numerical steps',
        no_global_optimum_claim=True)
    endpoint=EndpointSearchResult(config.geometry.h_gap_bounds_m[0],config.geometry.h_rib_bounds_m[0],wi,wo,D,
        np.array([wave]),records,trace,summary['strict_target_met'],[],backend.endpoint_isolated_domain_info(),
        search_method=METHOD,search_summary=summary)
    backend._block1_mode_profiles=evaluator.mode_profiles
    summary['endpoint_consistency']=backend.require_endpoint_consistency(endpoint,progress=progress)
    write_json(out/'ratio_verification.json',summary)
    return endpoint,summary


def final_resolution_check(backend,config,out,endpoint,verification,progress):
    """Recheck actual selected widths, since seed-point convergence is insufficient."""
    from .block0 import (NativeEvaluator,base_profiles,comparison_grid,
                         domain_reference_profile,compare_samples,compare_saved_coefficients)
    evaluator=NativeEvaluator(config,backend)
    p=base_profiles(config)['coupled']
    p=replace(p,**comparison_grid(config,p,'coupled'))
    expanded=p
    for axis in ('domain_x','domain_top','domain_bottom'):
        expanded=domain_reference_profile(config,expanded,'coupled',axis,1.5)
    profiles={'selected':p,'finer':replace(p,dx_m=p.dx_m/2,dy_m=p.dy_m/2),'expanded':expanded}
    sections=((endpoint.w1_input_m,config.geometry.d_c2c_input_m),
              (endpoint.w1_output_m,config.geometry.d_c2c_output_m),(verification['phase_width_m'],0.))
    saved=[row['coefficients'] for row in verification['endpoint_consistency']['coefficient_checks']]
    saved.append(verification['phase_coefficients'])
    results={}; comparisons=[]
    report={'method':'selected_endpoint_resolution_recheck_v1','passed':False,'profiles':{},'comparisons':comparisons}
    try:
        for name,profile in profiles.items():
            progress.note('Verify final endpoint resolution: '+name,force=True)
            values=[]
            for i,(width,offset) in enumerate(sections):
                case=dict(w1_m=width,d_c2c_m=offset,wavelength_m=config.device.target_wavelength_m,
                    h_gap_m=endpoint.h_gap_m,h_rib_m=endpoint.h_rib_m,state='cross')
                value=evaluator('coupled',case,profile);values.append(value)
                np.savez_compressed(out/f'final_resolution_{name}_{i}.npz',**value)
            results[name]=values
            report['profiles'][name]={'profile':asdict(profile),'metrics':ratio_metrics(values[2]['kappa'],values[0]['delta_beta'],values[1]['delta_beta'])}
            if name=='selected':
                checks=[compare_saved_coefficients(config,a,b) for a,b in zip(saved,values)]
                report['production_adapter_comparisons']=checks
                if not all(c['passed'] for c in checks):
                    raise NumericalResolutionError('Production mode selection/profile does not reproduce the tested numerical profile.')
            else:
                checks=[compare_samples(config,a,b) for a,b in zip(results['selected'],values)]
                change=abs(report['profiles']['selected']['metrics']['ratio']-report['profiles'][name]['metrics']['ratio'])
                comparisons.append(dict(reference=name,checks=checks,absolute_ratio_change=change,
                                        passed=all(c['passed'] for c in checks) and change<.00025))
                if not comparisons[-1]['passed']:
                    raise NumericalResolutionError('Final selected endpoint ratio or coefficients are not stable to '+name+' settings. See final_resolution_check.json.')
            write_json(out/'final_resolution_check.json',report)
        report['passed']=True
        return report
    finally:
        evaluator.close()
        write_json(out/'final_resolution_check.json',report)


def main(argv=None):
    from .config import load_config
    from .native_backend import NativeLumapiBackend
    from .runtime import RunBudget, output_attempt
    from .progress import ProgressReporter
    from .blocks import export_endpoint
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    root=Path(args.out).resolve()
    config=load_config(args.config)
    if config.solver.endpoint_compact_x or config.solver.calibration is not None:
        raise ValueError('Ratio refinement requires explicit full-domain config and no borrowed calibration certificate.')
    if config.device.wavelength_policy!='single_wavelength_v1':raise ValueError('Single wavelength required.')
    if config.execution.max_solves is None or config.execution.max_seconds is None:
        raise ValueError('Explicit wall and solve caps required.')
    seeds=(.9358771158340885e-6,1.3458227080677202e-6)
    phase=1.1069985555218707e-6
    with output_attempt(root,'vlac ratio-refine') as out:
        progress=ProgressReporter('vlac ratio-refine',out)
        backend=NativeLumapiBackend(config,cache_path=root/'cache/native_fde_cache.sqlite',progress=progress)
        backend.budget=RunBudget(config.execution)
        report=dict(method=METHOD,status='running',execution_completed=False,started=time.time())
        try:
            with backend:
                progress.start_stage('MODE API/license preflight');backend.preflight(config.device.target_wavelength_m);progress.finish_stage()
                progress.start_stage('Focused mesh and fixed-lattice domain checks')
                selected=focused_study(backend,config,out,seeds,phase,progress)
                progress.finish_stage()
                backend.reconfigure(selected)
                write_json(out/'selected_configuration.json',{**selected.as_dict(),'project_root':str(selected.project_root)})
                progress.start_stage('Full-domain endpoint ratio refinement')
                endpoint,verification=refine_endpoints(backend,selected,out,seeds,phase,progress)
                progress.finish_stage()
                progress.start_stage('Final endpoint numerical resolution recheck')
                verification['final_resolution_check']=final_resolution_check(backend,selected,out,endpoint,verification,progress)
                write_json(out/'ratio_verification.json',verification)
                progress.finish_stage()
                if not verification['ratio_launch_gate_passed']:
                    raise NumericalResolutionError('Best verified direct ratio is outside the user-authorized relative 1% allowance.')
                export_endpoint(out,selected,endpoint,backend_name=backend.backend_name,backend=backend,
                    source=dict(method=METHOD,scope='User-authorized ratio-targeted alternative; not a maximin endpoint search'))
                report.update(status='complete_with_review' if not endpoint.converged else 'completed',execution_completed=True,
                              ratio=verification['metrics']['ratio'],block2_gate_passed=True)
                progress.finish()
        except Exception as exc:
            report.update(status='blocked_numerical' if isinstance(exc,NumericalResolutionError) else 'failed',error=f'{type(exc).__name__}: {exc}',block2_gate_passed=False)
            progress.fail(exc)
            raise
        finally:
            report.update(charged_fde_calls=backend.budget.solves,elapsed_seconds=time.time()-report['started'])
            write_json(out/'ratio_execution.json',report)
    return 0
