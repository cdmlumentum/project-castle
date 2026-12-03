"""Direct full-domain, geometry-specific endpoint search for user local meshes."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .block_io import write_json
from .endpoint import EndpointSearchResult
from .endpoint_constraints import endpoint_constraint_report, require_endpoint_constraints
from .modes import InvalidModeError
from .python_pso import EndpointEvaluator, _write_csv

METHOD='full_domain_local_mesh_v1'


def select_pair(samples, config):
    """Only directly solved, actual-endpoint records can establish the objective."""
    best=None
    pairs=[]
    for wi,a in sorted(samples.items()):
        if 'input' not in a['valid_ends']:continue
        for wo,b in sorted(samples.items()):
            if wi>=wo or 'output' not in b['valid_ends']:continue
            rows=[r for r in a['records'] if r['end']=='input']+[r for r in b['records'] if r['end']=='output']
            check=endpoint_constraint_report(rows,config.endpoint_search)
            if not check['passed']:continue
            score=min(abs(r['delta_beta_real_rad_per_m']) for r in rows)
            mismatch=check['magnitude_balance']['maximum_relative_mismatch']
            pair=dict(widths=[wi,wo],score=score,mismatch=mismatch,records=rows)
            pairs.append(dict(w1_input_m=wi,w1_output_m=wo,score=score,mismatch=mismatch))
            if best is None or (score,-mismatch)>(best['score'],-best['mismatch']):best=pair
    return best,pairs


def proposals(samples, config, best):
    """Interpolation proposes solves only, never endpoint optical results."""
    tolerance=config.endpoint_search.adaptive_width_tolerance_m
    widths=sorted(samples)
    result=[]
    # Brackets around the best direct widths are mandatory refinement candidates.
    if best:
        for w in best['widths']:
            i=widths.index(w)
            for j in (i-1,i+1):
                if 0<=j<len(widths) and abs(widths[j]-w)>tolerance:
                    result.append((w+widths[j])/2)
    # Inverse curves find a balanced pair when the initial direct grid misses
    # the narrow feasible strip. Never bridge invalid points or a sign switch.
    ranked=[]
    ratio=(2+config.endpoint_search.cross_magnitude_balance_rtol)/(2-config.endpoint_search.cross_magnitude_balance_rtol)
    for end,other,sign in (('input','output',-1),('output','input',1)):
        branches=[];branch=[]
        for w in widths:
            own=[r for r in samples[w]['records'] if r['end']==end]
            valid=end in samples[w]['valid_ends'] and all(sign*r['delta_beta_real_rad_per_m']>0 for r in own if r['state']=='cross')
            if not valid:
                if branch:branches.append(branch)
                branch=[]
            else:branch.append(w)
        if branch:branches.append(branch)
        for branch in branches:
            if len(branch)<2:continue
            coords=np.array(branch)*1e6
            rows=[[r for r in samples[w]['records'] if r['end']==end] for w in branch]
            values=np.array([[r['delta_beta_real_rad_per_m'] for r in rr] for rr in rows])
            curve=PchipInterpolator(coords,values,axis=0,extrapolate=False)
            cross=[i for i,r in enumerate(rows[0]) if r['state']=='cross']
            for fixed,sample in samples.items():
                if other not in sample['valid_ends']:continue
                fixedrows=[r for r in sample['records'] if r['end']==other]
                for k in cross:
                    edge=PchipInterpolator(coords,values[:,k],extrapolate=False)
                    for factor in (1.,ratio,1/ratio):
                        target=sign*abs(fixedrows[k]['delta_beta_real_rad_per_m'])*factor
                        for root in edge.solve(target,extrapolate=False):
                            w=float(root*1e-6)
                            if not np.isfinite(w) or not coords[0]<=root<=coords[-1]:continue
                            if (end=='input' and w>=fixed) or (end=='output' and fixed>=w):continue
                            score=min(np.min(np.abs(curve(root))),min(abs(r['delta_beta_real_rad_per_m']) for r in fixedrows))
                            ranked.append((-float(score),w))
    result += [w for _,w in sorted(ranked)]
    # If no pair or inverse proposal exists, explore every remaining interval
    # from largest to smallest, within the existing distinct-width allowance.
    if not best:
        result += [(a+b)/2 for _,a,b in sorted([(b-a,a,b) for a,b in zip(widths,widths[1:])],reverse=True)]
    distinct=[]
    for w in result:
        if (config.geometry.w1_min_m<=w<=config.geometry.w1_max_m and
                all(abs(w-v)>1e-12 for v in [*widths,*distinct])):
            distinct.append(w)
    return distinct


def search_endpoints_full_domain(backend,config,bank,*,progress=None,output_dir=None):
    """Maximin both-state detuning, with lower modes solved on each local mesh."""
    config.validate()
    if config.solver.local_mesh_policy is None or config.solver.endpoint_compact_x:
        raise ValueError('Explicit user local mesh and full-domain endpoints required.')
    out=Path(output_dir or config.resolved_path(config.output.directory));out.mkdir(parents=True,exist_ok=True)
    settings=config.endpoint_search;g=config.geometry
    checker=EndpointEvaluator(backend,config,bank,progress=progress)
    modes={};samples={};history=[];audits=[]
    profiles=[]

    def point(width,end,state,wave,use_cache=True):
        offset=g.d_c2c_input_m if end=='input' else g.d_c2c_output_m
        geometry=checker.geometry(width,offset,state,wave)
        requests=[backend._raw_request(geometry,wave,u,l) for u,l in ((1,0),(0,1))]
        try:
            raw=backend._raw_packets(requests,use_cache=use_cache)
        finally:
            if hasattr(backend,'_budget'):
                write_json(out/'endpoint_full_domain_status.json',dict(
                    method=METHOD,charged_fde_calls=backend._budget().solves,distinct_widths=len(samples),
                    current_width_m=width,current_end=end,current_state=state,
                    full_domain=True,local_dx_m=config.solver.local_dx_m,local_dy_m=config.solver.local_dy_m))
        audit=backend.require_shared_raw_mesh(raw,geometry)
        audits.append(dict(width_m=width,end=end,state=state,wavelength_m=wave,**audit))
        selected=[]
        for guide,packet in zip(('upper','lower'),raw):
            key=(end,state,float(wave),guide)
            available=[(abs(w-width),mode) for (k,w),mode in modes.items() if k==key]
            reference=min(available,key=lambda v:v[0])[1] if available else None
            from .native_backend import scalar,pack_references,snapshot_from_native
            from .modes import ModeReference
            refs=() if reference is None else (ModeReference(reference,reference,(reference,reference)),)
            if config.solver.tracking_method=='guarded_translation_v1':
                from .tracking import select_isolated
                candidates=[snapshot_from_native(v) for v in packet['items'][:int(scalar(packet['n']))]]
                mode,overlap=select_isolated(candidates,refs,guide,config)
            else:
                value=backend._call_native('vlac_select_isolated',[packet,pack_references(refs),guide])
                mode=snapshot_from_native(value['mode']);overlap=float(scalar(value['overlap']))
            checker.check_mode(mode,overlap,reference,geometry,wave,guide)
            selected.append((mode,overlap,key))
        # Rejected references never advance either guide's chain.
        for mode,_,key in selected:modes[key,width]=mode
        if not use_cache:
            from .endpoint_diagnostics import profile_packet
            for (mode,_,_),guide in zip(selected,('upper','lower')):
                profiles.append(profile_packet(backend,mode,geometry,wave,guide,end))
        upper,lower=selected
        bu,bl=[2*np.pi*item[0].neff/wave for item in selected]
        return dict(h_gap_m=geometry.h_gap_m,h_rib_m=geometry.h_rib_m,w1_m=width,end=end,d_c2c_m=offset,
            state=state,wavelength_m=float(wave),beta_upper_real_rad_per_m=float(bu.real),beta_upper_imag_rad_per_m=float(bu.imag),
            beta_lower_real_rad_per_m=float(bl.real),beta_lower_imag_rad_per_m=float(bl.imag),
            delta_beta_real_rad_per_m=float((bu-bl).real),delta_beta_imag_rad_per_m=float((bu-bl).imag),
            upper_mode_identity=upper[0].identity,lower_mode_identity=lower[0].identity,
            upper_te_fraction=upper[0].te_fraction,lower_te_fraction=lower[0].te_fraction,
            upper_tracking_overlap=upper[1],lower_tracking_overlap=lower[1])

    def save():
        write_json(out/'endpoint_full_domain_samples.json',[dict(width_m=w,**v) for w,v in sorted(samples.items())])
        write_json(out/'endpoint_full_domain_history.json',history)
        write_json(out/'endpoint_local_mesh_audits.json',audits)
        rows=[r for s in samples.values() for r in s['records']]
        _write_csv(out/'endpoint_width_detunings.csv',rows)
        if hasattr(backend,'_budget'):
            write_json(out/'endpoint_full_domain_status.json',dict(
                method=METHOD,charged_fde_calls=backend._budget().solves,distinct_widths=len(samples),
                full_domain=True,local_dx_m=config.solver.local_dx_m,local_dy_m=config.solver.local_dy_m))

    def sample(width):
        width=float(width)
        if width in samples:return
        rows=[];valid=[];errors=[]
        for end in ('input','output'):
            current=[]
            try:
                for state in ('cross','bar'):
                    for wave in checker.wavelengths:current.append(point(width,end,state,float(wave)))
                valid.append(end)
            except InvalidModeError as exc:
                errors.append(dict(end=end,error=str(exc)))
            rows+=current
        samples[width]=dict(records=rows,valid_ends=valid,errors=errors)
        save()
        if progress:progress.update(len(samples),total=settings.adaptive_max_widths,detail=f'full-domain width {width*1e6:.7f} um')

    if progress:progress.start_stage('Endpoint detuning search',total=settings.adaptive_max_widths,unit='direct full-domain widths')
    for width in np.linspace(g.w1_min_m,g.w1_max_m,settings.adaptive_initial_widths):sample(width)
    previous=None;converged=False
    while True:
        best,pairs=select_pair(samples,config)
        relative=None if best is None or previous is None else abs(best['score']-previous)/max(abs(best['score']),1e-30)
        candidates=proposals(samples,config,best)
        widths=sorted(samples)
        bracket=max([abs(widths[j]-w) for w in best['widths'] for j in
                     (widths.index(w)-1,widths.index(w)+1) if 0<=j<len(widths)] or [0.]) if best else float('inf')
        converged=bool(best and relative is not None and relative<=settings.adaptive_objective_rtol and bracket<=settings.adaptive_width_tolerance_m)
        history.append(dict(distinct_widths=len(samples),best=best,relative_objective_change=relative,
                            maximum_selected_width_bracket_m=bracket if np.isfinite(bracket) else None,converged=converged))
        _write_csv(out/'endpoint_pairs.csv',pairs);save()
        if converged or len(samples)>=settings.adaptive_max_widths or not candidates:break
        previous=best['score'] if best else None
        for width in candidates[:min(4,settings.adaptive_max_widths-len(samples))]:sample(width)
    if best is None:raise RuntimeError('No directly sampled full-domain endpoint pair passed the existing constraints.')
    if progress:progress.finish_stage();progress.start_stage('Fresh full-domain endpoint verification')
    fresh=[point(w,end,state,float(wave),False) for end,w in zip(('input','output'),best['widths'])
           for state in ('cross','bar') for wave in checker.wavelengths]
    require_endpoint_constraints(fresh,settings)
    optical_fields=[f'{kind}_{part}_rad_per_m' for kind in ('beta_upper','beta_lower','delta_beta') for part in ('real','imag')]
    if not np.allclose([[r[k] for k in optical_fields] for r in fresh],
                       [[r[k] for k in optical_fields] for r in best['records']],rtol=1e-6,atol=1e-3):
        raise RuntimeError('Fresh full-domain endpoint coefficients did not reproduce the direct search.')
    backend._block1_mode_profiles=profiles
    domain=backend.endpoint_isolated_domain_info(compact_x=False)
    domain['user_local_mesh']=dict(policy=config.solver.local_mesh_policy,dx_m=config.solver.local_dx_m,dy_m=config.solver.local_dy_m,
                                   convergence_established=False)
    summary=dict(method=METHOD,distinct_widths=len(samples),fresh_verification_solves=8*len(checker.wavelengths),
                 lower_references='Per actual width, endpoint offset and liquid state; shared actual grids checked',
                 objective='Maximum direct minimum absolute detuning over both ends/states/design wavelengths',
                 no_global_optimum_claim=True,search_converged=converged,transverse_convergence_established=False)
    result=EndpointSearchResult(g.h_gap_bounds_m[0],g.h_rib_bounds_m[0],*best['widths'],
        min(abs(r['delta_beta_real_rad_per_m']) for r in fresh),np.asarray(checker.wavelengths),fresh,pairs,
        converged,history,domain,search_method=METHOD,search_summary=summary)
    summary['endpoint_consistency']=backend.require_endpoint_consistency(result,progress=progress)
    write_json(out/'endpoint_full_domain_verification.json',dict(summary,endpoint_records=fresh));save()
    if progress:progress.finish_stage()
    return result
