"""Direct, tracked offset sweeps and finite-grid broadband capacity estimates.

Capacity is an upper-envelope construction bound, not a broadband target-fit
certificate. One offset is shared across wavelengths at each geometry anchor.
"""

from .spectral import design_wavelengths, require_design_grid
import numpy as np
from .numerical_policies import offset_mask, require_principal_coefficients, SIGNED_OFFSETS
from .geometry import blackman_theta


def capacity_path(rows, offsets, z, config):
    from .sweep_anchored import monotone_path
    rows = np.asarray(rows, complex)
    require_principal_coefficients(rows, config)
    offsets, z = np.asarray(offsets), np.asarray(z)
    if config.optimizer.offset_policy == SIGNED_OFFSETS and not np.any(z == config.device.length_m/2):
        raise ValueError('Signed capacity requires an exact midpoint anchor.')
    if (rows.ndim != 3 or rows.shape[0] != len(z) or rows.shape[1] != len(design_wavelengths(config)) or rows.shape[2] != len(offsets)
            or len(z) < 3 or np.any(np.diff(z) <= 0) or not np.all(np.isfinite(z))
            or not np.all(np.isfinite(offsets)) or len(offsets)<1
            or not (np.all(np.diff(offsets)>0) or np.all(np.diff(offsets)<0))
            or not np.allclose(np.asarray(offsets)[[0,-1]],
                [config.geometry.d_c2c_input_m,config.geometry.d_c2c_output_m],rtol=0,atol=1e-15)):
        raise ValueError('Malformed coupling capacity table.')
    finite = np.all(np.isfinite(rows), axis=1)
    # Imaginary coupling is retained in tables and fits. It cannot inflate the
    # capacity of a real target; eligibility uses existing coefficient tolerances.
    imaginary_ok = np.all(abs(rows.imag) <= config.convergence.coefficient_atol_rad_per_m
                          + config.convergence.coefficient_rtol*abs(rows.real), axis=1)
    common = np.min(rows.real, axis=1)
    sine = np.sin(blackman_theta(z, config.device.length_m))
    interior = sine > 1e-12
    permitted = offset_mask(config, z, offsets)
    eligible = finite & imaginary_ok & (common > 0) & permitted
    supply = np.full(common.shape, -np.inf)
    np.divide(common, sine[:, None], out=supply, where=eligible & interior[:, None])
    valid_supply = supply[np.isfinite(supply)]
    if not valid_supply.size or valid_supply.max() <= 0:
        raise ValueError('No positive, valid real-target coupling capacity; optical data were not rescaled.')
    ceiling = float(valid_supply.max())
    for j in np.flatnonzero(~interior):
        supply[j] = np.where(finite[j] & imaginary_ok[j] & permitted[j], ceiling, -np.inf)
    indices = monotone_path(-supply, offsets, z, config.optimizer.maximum_slope_m_per_m)
    along = supply[np.arange(len(z)), indices]
    limiting = np.where(interior, along, np.inf)
    anchor = int(np.argmin(limiting))
    value = float(limiting[anchor])
    if not np.isfinite(value) or value <= 0:
        raise ValueError('No positive coupling capacity on a permitted endpoint-connected offset path.')
    return {'capacity_rad_per_m': value, 'path_indices': indices.tolist(),
            'capacity_witness_offset_m': offsets[indices].tolist(),
            'limiting_anchor': anchor, 'limiting_offset_index': int(indices[anchor]),
            'row_capacity_rad_per_m': np.max(supply, axis=1).tolist()}


def measure(config, widths, z, offsets, wavelengths, get_row, *, note=lambda text: None):
    """Evaluate the midpoint first, then refine sampled capacity with real solves.

    get_row caches complete tracked rows; adding offsets reuses raw FDE caches,
    while replaying mode/complex-branch tracking on the new ordered row.
    """
    require_design_grid(wavelengths,config)
    widths, z, offsets = np.asarray(widths), np.asarray(z), np.asarray(offsets)
    middle = int(np.argmin(abs(z-config.device.length_m/2)))
    if not np.isclose(z[middle], config.device.length_m/2, rtol=0, atol=1e-15):
        raise ValueError('Capacity selection requires an explicit midpoint anchor.')
    history, previous, converged = [], None, False
    reason = 'capacity_refinement_limit'
    for iteration in range(config.optimizer.capacity_max_refinements+1):
        note(f'Coupling capacity: midpoint width={widths[middle]*1e6:.6g} um, {len(offsets)} signed offsets.')
        midpoint, _ = get_row(float(widths[middle]), offsets)
        rows, rejected = [], 0
        for j, width in enumerate(widths):
            row, bad = get_row(float(width), offsets)
            rows.append(row); rejected += bad
        rows = np.asarray(rows)
        result = capacity_path(rows, offsets, z, config)
        common = np.min(midpoint.real, axis=0)
        valid = np.all(np.isfinite(midpoint), axis=0)
        valid &= offset_mask(config, z[[middle]], offsets)[0]
        valid &= np.all(abs(midpoint.imag) <= config.convergence.coefficient_atol_rad_per_m
                        + config.convergence.coefficient_rtol*abs(midpoint.real), axis=0)
        common = np.where(valid & (common > 0), common, -np.inf)
        if not np.isfinite(common).any():
            raise ValueError('No usable real-target midpoint coupling samples.')
        peak = int(np.argmax(common))
        midpoint_peak = float(common[peak])
        change = (None if previous is None else max(
            abs(result['capacity_rad_per_m']-previous[0])/previous[0],
            abs(midpoint_peak-previous[1])/previous[1]))
        history.append({'iteration': iteration, 'offset_samples': len(offsets),
                        'capacity_rad_per_m': result['capacity_rad_per_m'],
                        'midpoint_common_peak_rad_per_m': midpoint_peak,
                        'relative_capacity_change': change})
        if change is not None and change <= config.device.grid_convergence_rtol:
            converged, reason = True, 'sampled_peak_stability_passed'
            break
        if iteration == config.optimizer.capacity_max_refinements:
            break
        additions = []
        # Probe both sides of the midpoint peak and the path's bottleneck.
        for anchor, point in ((middle, peak), (result['limiting_anchor'], result['limiting_offset_index'])):
            for neighbor in (point-1, point+1):
                if 0 <= neighbor < len(offsets) and np.isfinite(rows[anchor, :, [point, neighbor]]).all():
                    additions.append((offsets[point]+offsets[neighbor])/2)
        proposed = np.unique(np.r_[offsets, additions])
        if offsets[0] > offsets[-1]: proposed = proposed[::-1]
        if len(proposed) == len(offsets):
            reason = 'no_valid_peak_refinement_interval'; break
        if len(proposed) > config.optimizer.sweep_samples_max:
            reason = 'capacity_sample_limit'; break
        previous = result['capacity_rad_per_m'], midpoint_peak
        offsets = proposed
    report = dict(result, schema_version=1, converged=converged, stop_reason=reason, history=history,
        coupling_branch_policy=config.solver.coupling_branch_policy, offset_policy=config.optimizer.offset_policy,
        midpoint_width_m=float(widths[middle]), midpoint_peak_offset_m=float(offsets[peak]),
        midpoint_common_peak_rad_per_m=midpoint_peak,
        midpoint_kappa_real_at_common_peak_rad_per_m=midpoint[:, peak].real.tolist(),
        midpoint_kappa_imag_at_common_peak_rad_per_m=midpoint[:, peak].imag.tolist(),
        wavelengths_m=np.asarray(wavelengths).tolist(),
        scope='Direct sampled positive-real coupling envelope on a monotone endpoint-connected path at configured design wavelengths; not exact target reachability, a global maximum, transverse convergence or physical validation.',
        imaginary_eligibility={'atol_rad_per_m': config.convergence.coefficient_atol_rad_per_m,
                               'rtol': config.convergence.coefficient_rtol},
        selection_table={'anchor_z_m': z.tolist(), 'width_m': widths.tolist(), 'offset_m': offsets.tolist(),
                         'kappa_real_rad_per_m': rows.real.tolist(), 'kappa_imag_rad_per_m': rows.imag.tolist()})
    note(f"Sampled coupling capacity={result['capacity_rad_per_m']:.6g} rad/m; peak stability={converged}.")
    return offsets, rows, rejected, report


def validate_evidence(report, config):
    from .config import ADAPTIVE_OFFSETS
    if config.optimizer.coupling_sampling == ADAPTIVE_OFFSETS:
        from .adaptive_coupling import validate_direct_table
        if report.get('sampling_policy') != ADAPTIVE_OFFSETS:
            raise ValueError('Capacity evidence requires its original adaptive sampling policy.')
        table = report['selection_table']
        validate_direct_table(table, config, table['width_m'], table['anchor_z_m'])
    elif report.get('sampling_policy') is not None:
        raise ValueError('Adaptive capacity evidence cannot be relabeled as a full sweep.')
    if (report.get('coupling_branch_policy', 'continued_complex_v1') != config.solver.coupling_branch_policy
            or report.get('offset_policy', 'unrestricted_v1') != config.optimizer.offset_policy):
        raise ValueError('Saved capacity numerical policies disagree with the configuration.')
    require_design_grid(report['wavelengths_m'],config)
    table = report['selection_table']
    z = np.asarray(table['anchor_z_m'])
    widths = np.asarray(table['width_m'])
    if (len(widths) != len(z) or not np.all(np.isfinite(widths))
            or np.any(widths < config.geometry.w1_min_m) or np.any(widths > config.geometry.w1_max_m)
            or not np.any(np.isclose(z,config.device.length_m/2,rtol=0,atol=1e-15))
            or np.any(np.diff(z) <= 0) or not np.allclose(z[[0,-1]], [0,config.device.length_m], rtol=0, atol=1e-15)):
        raise ValueError('Malformed capacity selection evidence.')
    rows = np.asarray(table['kappa_real_rad_per_m'], float)+1j*np.asarray(table['kappa_imag_rad_per_m'], float)
    actual = capacity_path(rows, table['offset_m'], z, config)
    if not np.isclose(actual['capacity_rad_per_m'], report['capacity_rad_per_m'], rtol=1e-12, atol=1e-9):
        raise ValueError('Saved capacity disagrees with its direct sweep evidence.')
    return actual
