"""Separate detuning and complex-coupling sweeps on 17 fixed geometry knots.

Geometry knots never follow the coefficient validation grid. All optical data
come from the supplied backend; synthetic optics are confined to labeled tests.
"""

from .spectral import design_wavelengths, wavelength_check
from dataclasses import asdict
import time

import numpy as np

from .block_io import digest, endpoint_data
from .checkpoints import Checkpoint
from .config import SEQUENTIAL_ANCHORS, GEOMETRY_ANCHORS, ADAPTIVE_OFFSETS
from .coupling_capacity import measure, capacity_path
from .geometry import AnchoredProfile
from .optimize import _axis_validation_errors, _check_fabrication_constraints
from .profile_planning import ProfilePlanner
from .profiles import ProfileSolution, evaluate_design_profiles, target_profiles, minimax_objective
from .provenance import checkpoint_identity
from .sequential import isolated_detuning_grid
from .sweep_anchored import coupling_row, interpolate_samples, monotone_path, signed_offset_grid
from .targets import FEASIBLE, specification, coupling_scale, notify
from .numerical_policies import offset_mask, validate_offset_profile, require_principal_coefficients


def component_objectives(coefficients, z, config, endpoint, target_spec):
    """Independent fit metrics; their maximum is only the legacy summary J."""
    dt, kt = target_profiles(z, config.device.length_m, endpoint.delta_beta_max_rad_per_m,
                             target_spec=target_spec)
    delta = np.array([[c.delta_beta.real for c in row] for row in coefficients])
    kappa = np.array([[c.kappa for c in row] for row in coefficients])
    return {'delta_beta': float(np.max(abs(delta-dt))/endpoint.delta_beta_max_rad_per_m),
            'kappa': float(np.max(abs(kappa-kt))/coupling_scale(endpoint.delta_beta_max_rad_per_m, target_spec))}


def width_identity(z, widths):
    return digest({'anchor_z_m': np.asarray(z), 'upper_width_m': np.asarray(widths),
                   'interpolation': 'pchip_anchors_v1'})


def initial_workload(config):
    """Pre-license work disclosure, not a solve-count or runtime guarantee."""
    result = {'method': SEQUENTIAL_ANCHORS, 'mandatory_geometry_anchors': GEOMETRY_ANCHORS,
        'mandatory_direct_check_locations': 2*GEOMETRY_ANCHORS-1,
        'wavelength_count': len(design_wavelengths(config)), 'initial_width_table_slots': len(design_wavelengths(config))*config.optimizer.sweep_width_samples,
        'initial_coupling_table_slots': len(design_wavelengths(config))*GEOMETRY_ANCHORS*config.optimizer.sweep_offset_samples,
        'anchor_coefficient_slots': len(design_wavelengths(config))*GEOMETRY_ANCHORS,
        'check_grid_coefficient_slots': len(design_wavelengths(config))*(2*GEOMETRY_ANCHORS-1),
        'note': 'Sample slots include reusable data and duplicate geometries; not fresh FDE calls. '
                'Endpoint preflight, lower modes, capacity probes, tracking recovery and refinements add work. '
                'Hard budgets can make the mandatory construction incomplete; no smaller geometry is substituted.'}
    if config.optimizer.coupling_sampling == ADAPTIVE_OFFSETS:
        result['coupling_sampling'] = ADAPTIVE_OFFSETS
        result['initial_coupling_table_slots'] = len(design_wavelengths(config))*(
            (GEOMETRY_ANCHORS-3)*config.optimizer.adaptive_offset_initial_samples+3)
        result['note'] += ' Adaptive slots include permitted offsets only; direct checks remain mandatory.'
    return result


def optimize_sequential_anchors(backend, config, bank, endpoint, *, progress=None, checkpoint_dir=None):
    """Finish the width stage, freeze w(z), then fit offsets and check geometry.

    The first 17-anchor construction AND 33-location direct check are mandatory.
    A hard budget interruption propagates as incomplete, never as a coarse fit.
    The soft completion planner can defer only additional offset-table or
    coefficient-grid refinement after that mandatory work has completed.
    """
    config.validate()
    o, d, g = config.optimizer, config.device, config.geometry
    z = np.linspace(0., d.length_m, GEOMETRY_ANCHORS)
    waves = design_wavelengths(config)
    scale = endpoint.delta_beta_max_rad_per_m
    if progress:
        progress.start_stage('Sequential 17-anchor construction', unit='tracked optical samples')
    backend.require_endpoint_consistency(endpoint, progress=progress)
    settings = asdict(o)
    for key in ('complete_within_seconds', 'max_function_evaluations_per_grid', 'max_grid_refinements'):
        settings.pop(key)
    checkpoint = (Checkpoint(checkpoint_dir, 'sequential_17_anchors', checkpoint_identity(config, 2,
        {'endpoint': endpoint_data(endpoint), 'settings': settings, 'anchor_z_m': z.tolist(),
         'max_coefficient_z': d.z_samples_max})) if checkpoint_dir is not None else None)
    state = checkpoint.load() if checkpoint is not None and config.execution.resume else None
    if state is None:
        state = {'width_tables': {}, 'isolated_checks': {}, 'rows': {}, 'profiles': {}, 'width': None}
    planner = ProfilePlanner(o.complete_within_seconds, started=getattr(progress, 'started', None))

    def save():
        if checkpoint is not None:
            checkpoint.save(state)

    def note(message):
        if progress:
            progress.note(message, force=True)

    def timed(fn, samples):
        start = time.monotonic()
        result = fn()
        planner.observe(time.monotonic()-start, samples)
        return result

    def isolated(widths):
        key = tuple(widths)
        if key not in state['isolated_checks']:
            state['isolated_checks'][key] = timed(lambda: isolated_detuning_grid(
                backend, config, bank, endpoint, None, np.linspace(0., d.length_m, len(widths)),
                waves, width_samples=widths), len(widths)*len(waves))
            save()
        return state['isolated_checks'][key]

    # Stage 1 is independent of coupling and of its target amplitude.
    if state['width'] is None:
        history = []
        nw = o.sweep_width_samples
        for refinement in range(o.max_grid_refinements+1):
            widths = np.linspace(endpoint.w1_input_m, endpoint.w1_output_m, nw)
            if nw not in state['width_tables']:
                note(f'Width stage: {nw} isolated widths; selecting all {GEOMETRY_ANCHORS} z anchors.')
                state['width_tables'][nw] = isolated(widths)
                save()
            table = state['width_tables'][nw]
            candidates = np.linspace(widths[0], widths[-1], (nw-1)*o.sweep_interpolation_subdivisions+1)
            predicted = interpolate_samples(widths, table, candidates)
            dt, _ = target_profiles(z, d.length_m, scale)
            costs = np.max(abs(predicted.real[:, None, :]-dt[None, :, None]), axis=0)/scale
            selected = candidates[monotone_path(costs, candidates, z, o.maximum_slope_m_per_m)]
            direct = isolated(selected)
            error = float(np.max(abs(direct-interpolate_samples(widths, table, selected)))/scale)
            objective = float(np.max(abs(direct.real-dt))/scale)
            history.append({'refinement': refinement, 'sweep_samples': nw, 'objective': objective,
                            'table_error': error, 'table_converged': error <= d.grid_convergence_rtol})
            if error <= d.grid_convergence_rtol or refinement == o.max_grid_refinements or 2*nw-1 > o.sweep_samples_max:
                break
            nw = 2*nw-1
        state['width'] = {'status': 'frozen', 'anchor_count': GEOMETRY_ANCHORS,
            'anchor_z_m': z.tolist(), 'selected_width_m': selected.tolist(),
            'freeze_id': width_identity(z, selected), 'objective': objective, 'table_error': error,
            'table_converged': error <= d.grid_convergence_rtol, 'history': history,
            'sweep_width_m': widths.tolist(), 'isolated_delta_real_rad_per_m': table.real.tolist(),
            'isolated_delta_imag_rad_per_m': table.imag.tolist(),
            'selected_delta_real_rad_per_m': direct.real.tolist(),
            'selected_delta_imag_rad_per_m': direct.imag.tolist()}
        save()
    width_stage = state['width']
    width_anchors = np.asarray(width_stage['selected_width_m'])
    if (width_stage['freeze_id'] != width_identity(z, width_anchors)
            or not np.array_equal(width_stage['anchor_z_m'], z)):
        raise ValueError('Frozen width checkpoint does not match the 17-anchor geometry.')
    wp = AnchoredProfile(d.length_m, z, width_anchors)
    for order, limit in ((1, o.maximum_slope_m_per_m), (2, o.maximum_curvature_per_m)):
        if limit is not None and wp.max_abs_derivative(order) > limit:
            raise ValueError('Frozen width curve violates the configured slope/curvature constraint.')
    note(f"Width stage frozen: {GEOMETRY_ANCHORS} anchors; J_delta={width_stage['objective']:.6g}; "
         f"table error={width_stage['table_error']:.6g}.")
    if progress:
        progress.checkpoint('width_stage_frozen', width_stage)

    adaptive = None
    if o.coupling_sampling == ADAPTIVE_OFFSETS:
        from .adaptive_coupling import AdaptiveOffsets
        adaptive = AdaptiveOffsets(backend, config, bank, endpoint, width_anchors, z, waves, state, save, note, timed)

    def get_row(width, offsets):
        key = float(width), tuple(offsets)
        if key not in state['rows']:
            note(f'Coupling stage: fixed width={width*1e6:.6g} um; {len(offsets)} signed offsets.')
            state['rows'][key] = timed(lambda: coupling_row(backend, config, bank, endpoint, width, offsets, waves),
                                      len(offsets)*len(waves))
            save()
        return state['rows'][key]

    offsets = signed_offset_grid(g.d_c2c_input_m, g.d_c2c_output_m, o.sweep_offset_samples)
    if state.get('target_spec') is None:
        if o.target_policy == FEASIBLE:
            if adaptive is not None:
                offsets, evidence = adaptive.measure_capacity()
            else:
                offsets, _, _, evidence = measure(config, width_anchors, z, offsets, waves, get_row, note=note)
            state['capacity_selection'] = evidence
            state['capacity_offsets'] = offsets
            state['target_spec'] = specification(scale, policy=FEASIBLE,
                requested_ratio=o.requested_kappa_over_delta, capacity=evidence['capacity_rad_per_m'])
        else:
            if adaptive is not None:
                adaptive.initialize()
            state['target_spec'] = specification(scale)
        save()
    spec = state['target_spec']
    notify(spec, progress)
    kscale = coupling_scale(scale, spec)
    _, kt = target_profiles(z, d.length_m, scale, target_spec=spec)

    def evaluate(offset_anchors, locations):
        key = tuple(offset_anchors), tuple(locations)
        if key not in state['profiles']:
            state['profiles'][key] = timed(lambda: evaluate_design_profiles(backend, config, bank, endpoint,
                width_anchors, offset_anchors, locations, waves, state='cross', anchor_z_m=z), len(locations)*len(waves))
            save()
        return state['profiles'][key]

    # Stage 2 refines offset tables only. No width-selection call is made here.
    history = state.setdefault('adaptive_offset_history', []) if adaptive is not None else []
    first_refinement = state.get('adaptive_offset_refinement', 0) if adaptive is not None else 0
    nd = o.sweep_offset_samples
    for refinement in range(first_refinement, max(first_refinement, o.max_grid_refinements)+1):
        if adaptive is not None:
            offset_anchors, chosen_prediction, offsets, rows = adaptive.select(kt, kscale)
            rejected = sum(row['rejected'] for row in adaptive.rows.values())
        else:
            offsets = signed_offset_grid(g.d_c2c_input_m, g.d_c2c_output_m, nd)
            if state.get('capacity_offsets') is not None:
                offsets = np.unique(np.r_[offsets, state['capacity_offsets']])
                if g.d_c2c_input_m > g.d_c2c_output_m:
                    offsets = offsets[::-1]
            if len(offsets) > o.sweep_samples_max:
                raise ValueError('Offset grid including capacity probes exceeds sweep_samples_max.')
            pairs = [get_row(float(width), offsets) for width in width_anchors]
            rows = np.asarray([row for row, _ in pairs])
            candidates = np.unique(np.r_[np.linspace(offsets.min(), offsets.max(),
                (len(offsets)-1)*o.sweep_interpolation_subdivisions+1), offsets])
            if offsets[0] > offsets[-1]:
                candidates = candidates[::-1]
            predictions = np.array([interpolate_samples(offsets, row, candidates) for row in rows])
            costs = np.max(abs(predictions-kt[:, None, None]), axis=1)/kscale
            costs[~np.isfinite(costs)] = np.inf
            costs = np.where(offset_mask(config, z, candidates), costs, np.inf)
            indices = monotone_path(costs, candidates, z, o.maximum_slope_m_per_m)
            offset_anchors = candidates[indices]
            chosen_prediction = np.array([predictions[j, :, indices[j]] for j in range(len(z))]).T
            rejected = sum(bad for _, bad in pairs)
        require_principal_coefficients(rows, config)
        dp = AnchoredProfile(d.length_m, z, offset_anchors)
        validate_offset_profile(config, dp)
        if _check_fabrication_constraints(config, wp, dp):
            raise ValueError('Sequential anchor geometry violates slope/curvature constraints.')
        actual = evaluate(offset_anchors, z)
        actual_kappa = np.array([[c.kappa for c in row] for row in actual])
        table_error = float(np.max(abs(actual_kappa-chosen_prediction))/kscale)
        objectives = component_objectives(actual, z, config, endpoint, spec)
        # Every completed candidate has all mandatory independent midpoint checks.
        check_z = np.sort(np.r_[z, (z[1:]+z[:-1])/2])
        checked = evaluate(offset_anchors, check_z)
        record = {'method': SEQUENTIAL_ANCHORS, 'stage': 'coupling', 'refinement': refinement,
            'success': bool(width_stage['table_converged'] and table_error <= d.grid_convergence_rtol),
            'objective': objectives['kappa'], 'width_objective': width_stage['objective'],
            'coupling_table_error': table_error, 'offset_sweep_samples': len(offsets),
            'geometry_anchor_count': GEOMETRY_ANCHORS, 'width_frozen_during_offset_fit': True,
            'frozen_width_id': width_stage['freeze_id'], 'selection_objective': 'complex_kappa_only',
            'target_fit_acceptance_threshold': None}
        if adaptive is not None and history and history[-1]['refinement'] == refinement:
            history[-1] = record
        else:
            history.append(record)
        if adaptive is not None:
            save()
        next_nd = 2*nd-1
        proposed = np.unique(np.r_[signed_offset_grid(g.d_c2c_input_m, g.d_c2c_output_m, next_nd),
                                   state.get('capacity_offsets', [])])
        if (table_error <= d.grid_convergence_rtol or refinement >= o.max_grid_refinements
                or (adaptive is None and len(proposed) > o.sweep_samples_max)):
            break
        work = (2*(len(z)-3) if adaptive is not None else len(z)*len(proposed))*len(waves)
        if not planner.allows(work, len(check_z)*len(waves)):
            history[-1]['stop_reason'] = 'completion_plan_offset_refinement_deferred'
            break
        if adaptive is not None and not adaptive.refine_targets(offset_anchors):
            history[-1]['stop_reason'] = 'adaptive_row_sample_limit'
            break
        if adaptive is not None:
            state['adaptive_offset_refinement'] = refinement+1
            save()
        nd = next_nd
    if width_stage['freeze_id'] != width_identity(z, width_anchors):
        raise ValueError('Width geometry changed during coupling fitting.')
    capacity_recheck = capacity_path(rows, offsets, z, config) if spec['policy'] == FEASIBLE else None
    if capacity_recheck is not None:
        capacity_recheck['frozen_target_within_sampled_capacity'] = bool(
            kscale <= capacity_recheck['capacity_rad_per_m']*(1+d.grid_convergence_rtol))
    isolated_delta = np.asarray(width_stage['selected_delta_real_rad_per_m'])
    coupled_delta = np.array([[c.delta_beta.real for c in row] for row in actual])
    detuning_change = float(np.max(abs(coupled_delta-isolated_delta))/scale)

    # Coefficient-grid refinement evaluates the SAME 17-knot geometry throughout.
    grid_history = []
    base_z, base = z, actual
    for refinement in range(o.max_grid_refinements+1):
        z_error = _axis_validation_errors(base, checked, base_z, check_z, 1, scale, kappa_scale=kscale)
        record = {'grid_refinement': refinement, 'n_z': len(base_z), 'checked_n_z': len(check_z),
            'geometry_anchor_count': GEOMETRY_ANCHORS, 'n_wavelengths': len(waves),
            'z_coefficient_interpolation_error': z_error, 'tolerance': d.grid_convergence_rtol,
            'width_table_error': width_stage['table_error'], 'coupling_table_error': table_error,
            'wavelength_check': wavelength_check(config),
            'wavelength_coefficient_interpolation_error': None,
            'grid_converged': bool(z_error <= d.grid_convergence_rtol),
            'geometry_frozen_during_checks': True}
        grid_history.append(record)
        if z_error <= d.grid_convergence_rtol:
            record['stop_reason'] = 'fixed_geometry_midpoint_check_passed'
            break
        next_z = np.sort(np.r_[check_z, (check_z[1:]+check_z[:-1])/2])
        if refinement == o.max_grid_refinements or len(next_z) > d.z_samples_max:
            record['stop_reason'] = 'coefficient_refinement_or_sample_limit'
            break
        if not planner.allows(len(next_z)*len(waves), len(next_z)*len(waves)):
            record['stop_reason'] = 'completion_plan_coefficient_refinement_deferred'
            break
        base_z, base = check_z, checked
        check_z = next_z
        checked = evaluate(offset_anchors, check_z)
    # Publish the denser DIRECT data, including all independently checked points.
    objective, dt, kt_dense = minimax_objective(checked, check_z, d.length_m, scale, target_spec=spec)
    dense_objectives = component_objectives(checked, check_z, config, endpoint, spec)
    coupling_stage = {'status': 'complete', 'anchor_count': GEOMETRY_ANCHORS,
        'objective_at_anchors': objectives['kappa'], 'table_error': table_error,
        'table_converged': table_error <= d.grid_convergence_rtol,
        'width_frozen_during_offset_fit': True, 'frozen_width_id': width_stage['freeze_id'],
        'post_offset_detuning_change_normalized': detuning_change,
        'detuning_recheck_passed': detuning_change <= d.grid_convergence_rtol}
    report = {'method': SEQUENTIAL_ANCHORS, 'units': 'SI', 'anchor_z_m': z.tolist(),
        'selected_width_m': width_anchors.tolist(), 'selected_offset_m': offset_anchors.tolist(),
        'width_sweep_m': width_stage['sweep_width_m'], 'offset_sweep_m': offsets.tolist(),
        'kappa_real_rad_per_m': rows.real.tolist(), 'kappa_imag_rad_per_m': rows.imag.tolist(),
        'valid_samples': np.isfinite(rows).tolist(), 'wavelengths_m': waves.tolist(),
        'coupling_array_order': 'anchor, wavelength, signed offset',
        'rejected_offset_samples': rejected,
        'target_spec': spec, 'capacity_selection': state.get('capacity_selection'),
        'capacity_recheck': capacity_recheck, 'optimizer_called': False,
        'combined_objective_used_for_selection': False, 'initial_workload': initial_workload(config),
        'stages': {'width': width_stage, 'coupling': coupling_stage,
                   'validation': {'status': 'complete', 'minimum_required_locations': 33,
                       'direct_locations': len(check_z), 'objectives': dense_objectives,
                       'geometry_frozen': True, 'target_fit_acceptance_threshold': None}},
        'sample_slot_counts': {'isolated_width': len(width_stage['sweep_width_m'])*len(waves),
                              'coupling_table': int(rows.size)}, 'counts_are_not_fresh_fde_solves': True}
    if adaptive is not None:
        report['coupling_sampling'] = adaptive.summary()
        report['coupling_sampling']['selected_prediction_real_rad_per_m'] = chosen_prediction.real.tolist()
        report['coupling_sampling']['selected_prediction_imag_rad_per_m'] = chosen_prediction.imag.tolist()
        report['sample_slot_counts']['coupling_table'] = report['coupling_sampling']['direct_sample_slots']
    converged = bool(width_stage['table_converged'] and coupling_stage['table_converged']
                     and coupling_stage['detuning_recheck_passed'] and grid_history[-1]['grid_converged'])
    solution = ProfileSolution(width_anchors, offset_anchors, check_z, waves, dt, kt_dense, checked,
        objective, history, grid_history, converged, 'pchip_anchors_v1', z.copy(), report, spec)
    state['last_solution'] = solution
    save()
    if progress:
        progress.checkpoint('sequential_17_stages', report['stages'])
        progress.finish_stage(f"17 fixed geometry anchors; {len(check_z)} direct z locations; "
            f"J_delta={dense_objectives['delta_beta']:.6g}; J_kappa={dense_objectives['kappa']:.6g}; "
            f"grid_converged={converged}")
    return solution


def validate_stages(solution, endpoint, config):
    """Verify the mandatory staged geometry and diagnostics on handoff load."""
    z = np.linspace(0., config.device.length_m, GEOMETRY_ANCHORS)
    if not np.array_equal(solution.anchor_z_m, z) or len(solution.w1_control_m) != GEOMETRY_ANCHORS:
        raise ValueError('Sequential method requires exactly 17 fixed uniform geometry anchors.')
    required = np.sort(np.r_[z, (z[1:]+z[:-1])/2])
    if any(not np.any(np.isclose(solution.z_m, coordinate, rtol=0, atol=1e-15)) for coordinate in required):
        raise ValueError('Sequential method requires direct coefficients at all 33 anchor/midpoint locations.')
    report = solution.sweep_report or {}
    if config.optimizer.coupling_sampling == ADAPTIVE_OFFSETS:
        from .adaptive_coupling import validate_sampling
        validate_sampling(report.get('coupling_sampling'), config, solution)
    elif report.get('coupling_sampling') is not None:
        raise ValueError('Adaptive sampling evidence requires its original named policy.')
    stages = report.get('stages', {})
    width, coupling, validation = (stages.get(key, {}) for key in ('width', 'coupling', 'validation'))
    frozen = width_identity(z, solution.w1_control_m)
    if (report.get('method') != SEQUENTIAL_ANCHORS or width.get('status') != 'frozen'
            or coupling.get('status') != 'complete' or validation.get('status') != 'complete'
            or width.get('freeze_id') != frozen or coupling.get('frozen_width_id') != frozen
            or not coupling.get('width_frozen_during_offset_fit') or not validation.get('geometry_frozen')
            or report.get('combined_objective_used_for_selection') is not False
            or not np.array_equal(width.get('selected_width_m'), solution.w1_control_m)
            or not np.array_equal(report.get('anchor_z_m'), z)
            or not np.array_equal(report.get('selected_width_m'), solution.w1_control_m)
            or not np.array_equal(report.get('selected_offset_m'), solution.d_c2c_control_m)
            or width.get('anchor_count') != GEOMETRY_ANCHORS or coupling.get('anchor_count') != GEOMETRY_ANCHORS
            or validation.get('direct_locations') != len(solution.z_m)):
        raise ValueError('Sequential stage evidence is incomplete or its frozen geometry changed.')
    isolated = (np.asarray(width['selected_delta_real_rad_per_m'])
                + 1j*np.asarray(width['selected_delta_imag_rad_per_m']))
    table = np.asarray(width['isolated_delta_real_rad_per_m'])+1j*np.asarray(width['isolated_delta_imag_rad_per_m'])
    samples = np.asarray(width['sweep_width_m'])
    dt, _ = target_profiles(z, config.device.length_m, endpoint.delta_beta_max_rad_per_m)
    if (isolated.shape != (len(design_wavelengths(config)), GEOMETRY_ANCHORS) or table.shape != (len(design_wavelengths(config)),len(samples))
            or len(samples)<3 or np.any(np.diff(samples)<=0)
            or not np.all(np.isfinite(table)) or not np.all(np.isfinite(isolated))):
        raise ValueError('Malformed direct width-stage evidence.')
    scale = endpoint.delta_beta_max_rad_per_m
    measured_width_error = float(np.max(abs(isolated-interpolate_samples(samples,table,solution.w1_control_m)))/scale)
    if (not np.isclose(width['objective'],float(np.max(abs(isolated.real-dt))/scale),rtol=1e-9,atol=1e-7)
            or not np.isclose(width['table_error'],measured_width_error,rtol=1e-9,atol=1e-7)
            or width['table_converged'] != (measured_width_error <= config.device.grid_convergence_rtol)):
        raise ValueError('Width-stage metrics disagree with their direct optical evidence.')
    evidence = report.get('capacity_selection')
    if evidence is not None and (not np.array_equal(evidence['selection_table']['width_m'], solution.w1_control_m)
                                or not np.array_equal(evidence['selection_table']['anchor_z_m'], z)):
        raise ValueError('Capacity evidence must use the frozen 17-width geometry.')
    actual = component_objectives(solution.cross_coefficients, solution.z_m, config, endpoint, solution.target_spec)
    if any(not np.isclose(validation.get('objectives', {}).get(key, np.nan), value, rtol=1e-9, atol=1e-7)
           for key, value in actual.items()):
        raise ValueError('Sequential objectives disagree with the direct coefficient grid.')
