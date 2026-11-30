"""Direct broadband characterization of frozen geometry, without optimization."""
from dataclasses import replace
import numpy as np
from scipy.interpolate import PchipInterpolator

from .block_io import coefficient_data, decode_coefficients, digest, geometry_data, validate_grid
from .checkpoints import Checkpoint
from .profiles import evaluate_design_profiles
from .provenance import checkpoint_identity
from .runtime import checkpoint_directory
from .spectral import design_wavelengths, is_single, assessment_wavelengths, interpolate_wavelengths


def refine(axis):
    return np.sort(np.r_[axis, (axis[:-1]+axis[1:])/2])


def assessment_endpoints(backend, config, bank, endpoint, wavelengths, records):
    """Independently verify new spectral endpoints on the frozen geometry.

    These are assessment baselines, not new optimized Block 1 endpoints. No
    endpoint balance, design D, target K or geometry is changed by this check.
    """
    if config.solver.tracking_method != 'guarded_translation_v1':
        return endpoint
    from .geometry import make_geometry
    from .tracking import require_anchor_match, EndpointConsistencyError
    for wave in wavelengths:
        if any(abs(r['wavelength_m']-wave)<1e-15 for r in records):
            continue
        for state in ('cross', 'bar'):
            liquid = bank.liquid_cross if state=='cross' else bank.liquid_bar
            for end, width, offset in (('input',endpoint.w1_input_m,config.geometry.d_c2c_input_m),
                                       ('output',endpoint.w1_output_m,config.geometry.d_c2c_output_m)):
                geometry = make_geometry(config.geometry,w1_m=width,h_rib_m=endpoint.h_rib_m,
                    h_gap_m=endpoint.h_gap_m,d_c2c_m=offset,state=state,liquid_index=float(liquid.index(wave)))
                row = {'end':end,'state':state,'wavelength_m':float(wave)}
                betas = {}
                for guide in ('upper','lower'):
                    compact, compact_overlap = backend.solve_isolated_mode(geometry,float(wave),guide=guide,reference=None,compact_x=True)
                    full, full_overlap = backend.solve_isolated_mode(geometry,float(wave),guide=guide,reference=None,compact_x=False)
                    overlap = require_anchor_match(compact,full,config)
                    error = abs(compact.neff-full.neff)
                    if (error>config.solver.domain_convergence_neff_tolerance
                            or min(compact_overlap,full_overlap)<config.solver.minimum_mode_overlap):
                        raise EndpointConsistencyError('Assessment endpoint compact/full comparison failed.')
                    beta = 2*np.pi*compact.neff/wave
                    betas[guide] = beta
                    row.update({f'beta_{guide}_real_rad_per_m':float(beta.real),
                                f'beta_{guide}_imag_rad_per_m':float(beta.imag),
                                f'{guide}_field_overlap':float(overlap),f'{guide}_domain_neff_error':float(error)})
                delta = betas['upper']-betas['lower']
                row.update(delta_beta_real_rad_per_m=float(delta.real),delta_beta_imag_rad_per_m=float(delta.imag))
                records.append(row)
    return replace(endpoint,endpoint_records=records)


def interpolation_error(base, actual, z, wavelengths, zz, ww, scale, length, *, kappa_scale=None):
    error = 0.
    for name, normalization in (('delta_beta', scale), ('kappa', scale/2 if kappa_scale is None else kappa_scale)):
        values = np.array([[getattr(c, name) for c in row] for row in base], complex)
        expected = np.array([[getattr(c, name) for c in row] for row in actual], complex)
        predicted = []
        for component in (values.real, values.imag):
            along_z = PchipInterpolator(z, component, axis=1)(zz)
            predicted.append(interpolate_wavelengths(wavelengths, along_z, ww))
        error = max(error, float(np.max(abs(expected-predicted[0]-1j*predicted[1])))/max(normalization, 1e-30))
    # Common imaginary beta controls absolute guided power even when detuning
    # and coupling are constant. Bound its first-order log-power error as well.
    mean = np.array([[(c.beta_upper+c.beta_lower).imag/2 for c in row] for row in base])
    actual_mean = np.array([[(c.beta_upper+c.beta_lower).imag/2 for c in row] for row in actual])
    predicted_mean = interpolate_wavelengths(wavelengths, PchipInterpolator(z,mean,axis=1)(zz), ww)
    error = max(error, float(2*length*np.max(abs(actual_mean-predicted_mean))))
    return error


def characterize_profile(backend, config, bank, endpoint, solution, *, progress=None, endpoint_wavelengths_only=False):
    method = 'direct_nested_z_band_edges_v1' if endpoint_wavelengths_only else 'direct_nested_tensor_pchip_v1'
    explicit = config.characterization.wavelengths_m is not None
    if explicit:
        method = 'direct_nested_assessment_v1'
    elif is_single(config):
        method = 'direct_nested_z_single_wavelength_v1'
    geometry = geometry_data(config, endpoint, solution)
    identity = checkpoint_identity(config, 3, {'geometry': geometry['geometry_id'], 'target_spec': solution.target_spec,
        'sampling': {'initial_wavelengths': config.device.wavelength_samples_initial,
                     'max_z': config.device.z_samples_max, 'max_wavelengths': config.device.wavelength_samples_max},
        'method': method, 'assessment_wavelengths': config.characterization.wavelengths_m,
        'assessment_limit': config.characterization.wavelength_samples_max,
        'initial_z': solution.z_m, 'initial_wavelengths': solution.wavelengths_m})
    checkpoint = Checkpoint(checkpoint_directory(config), 'characterization', identity)
    saved = checkpoint.load() if config.execution.resume else None
    if saved and saved.get('complete'):
        validate_characterization(saved['result'], config, endpoint, solution)
        return saved['result']
    z = np.asarray(saved['z'] if saved else solution.z_m)
    initial_wavelengths = (assessment_wavelengths(config) if explicit or is_single(config) else
        [config.device.wavelength_min_m,config.device.wavelength_max_m] if endpoint_wavelengths_only
        else np.unique(np.r_[solution.wavelengths_m,np.linspace(config.device.wavelength_min_m,
                         config.device.wavelength_max_m,config.device.wavelength_samples_initial)]))
    wavelengths = np.asarray(saved['wavelengths'] if saved else initial_wavelengths)
    fixed_spectrum = len(initial_wavelengths) == 1 or endpoint_wavelengths_only and not explicit
    if fixed_spectrum and not np.array_equal(wavelengths,initial_wavelengths):
        raise ValueError('Endpoint-only characterization cannot resume an interior-wavelength grid.')
    history = saved['history'] if saved else []
    grids = saved['grids'] if saved else None
    endpoint_records = list(endpoint.endpoint_records)
    def evaluate(zz, ww):
        checked_endpoint = assessment_endpoints(backend,config,bank,endpoint,ww,endpoint_records)
        return {state: evaluate_design_profiles(backend, config, bank, checked_endpoint,
                solution.w1_control_m, solution.d_c2c_control_m, zz, ww, state=state, progress=progress, anchor_z_m=solution.anchor_z_m)
                for state in ('cross', 'bar')}
    if grids is None:
        grids = evaluate(z, wavelengths)
    passed = False
    for iteration in range(len(history), config.characterization.max_refinements+1):
        zz, ww = refine(z), wavelengths if fixed_spectrum else refine(wavelengths)
        spectral_limit = (config.characterization.wavelength_samples_max if explicit
                          else config.device.wavelength_samples_max)
        if len(zz)>config.device.z_samples_max or len(ww)>spectral_limit:
            history.append({'iteration': iteration, 'passed': False, 'reason': 'axis_limit_before_independent_check'})
            break
        checked = evaluate(zz, ww)
        from .targets import coupling_scale
        errors = {state: interpolation_error(grids[state], checked[state], z, wavelengths, zz, ww,
                    endpoint.delta_beta_max_rad_per_m, config.device.length_m,
                    kappa_scale=coupling_scale(endpoint.delta_beta_max_rad_per_m,solution.target_spec)) for state in grids}
        quality = {state: validate_grid(checked[state], replace(solution, z_m=zz, wavelengths_m=ww), config)
                   for state in grids}
        passed = all(v <= config.device.grid_convergence_rtol for v in errors.values()) and all(v['passed'] for v in quality.values())
        history.append({'iteration': iteration, 'base_shape': [len(wavelengths), len(z)],
                        'retained_shape': [len(ww), len(zz)], 'errors': errors, 'quality': quality, 'passed': passed})
        z, wavelengths, grids = zz, ww, checked
        checkpoint.save({'z': z, 'wavelengths': wavelengths, 'grids': grids, 'history': history})
        if passed:
            break
    result = {'schema_version': 1, 'method': method, 'target_spec': solution.target_spec,
              'assessment_wavelengths_m': config.characterization.wavelengths_m if explicit else None,
              'design_wavelengths_m': design_wavelengths(config).tolist(),
              'assessment_endpoint_records': endpoint_records if explicit else None,
              'geometry_id': geometry['geometry_id'], 'z_m': z.tolist(), 'wavelengths_m': wavelengths.tolist(),
              'cross': coefficient_data(grids['cross']), 'bar': coefficient_data(grids['bar']),
              'validation': {'status': 'passed' if passed else 'review', 'sampling_converged': passed,
                             'tolerance': config.device.grid_convergence_rtol, 'history': history,
                             'error_metric': 'max normalized complex detuning/coupling error and 2*length*common-attenuation error',
                             'profile_optimized': False, 'physical_device_validation': False,
                             'wavelength_validation':('not applicable: single wavelength; no bandwidth claim' if len(wavelengths)==1 else
                                 'endpoint wavelengths only; no interior checks' if fixed_spectrum else 'joint wavelength midpoint checks'),
                             'scope': ('Direct cross/bar z checks at the single saved wavelength.' if len(wavelengths)==1 else
                                 'Direct cross/bar z interpolation checks at endpoint wavelengths only.' if fixed_spectrum else
                                       'Direct cross/bar coefficient interpolation checks in z and wavelength, including joint midpoints.')}}
    result['sha256'] = digest(result)
    validate_characterization(result, config, endpoint, solution)
    checkpoint.save({'complete': passed, 'result': result, 'z': z, 'wavelengths': wavelengths,
                     'grids': grids, 'history': history})
    return result


def validate_characterization(value, config, endpoint, solution):
    raw = dict(value)
    expected = raw.pop('sha256', None)
    if value.get('schema_version') != 1 or expected != digest(raw):
        raise ValueError('Unsupported or corrupt characterization dataset')
    if value['geometry_id'] != geometry_data(config, endpoint, solution)['geometry_id']:
        raise ValueError('Characterization belongs to different frozen geometry')
    if value.get('target_spec') != solution.target_spec:
        raise ValueError('Characterization uses different target normalization')
    if 'design_wavelengths_m' in value and not np.array_equal(value['design_wavelengths_m'],design_wavelengths(config)):
        raise ValueError('Characterization belongs to a different design wavelength policy.')
    z, wavelengths = np.asarray(value['z_m']), np.asarray(value['wavelengths_m'])
    method = value.get('method')
    if method not in {'direct_nested_z_band_edges_v1','direct_nested_tensor_pchip_v1',
                      'direct_nested_z_single_wavelength_v1','direct_nested_assessment_v1'}:
        raise ValueError('Unsupported characterization method.')
    endpoint_only = method=='direct_nested_z_band_edges_v1'
    single = method=='direct_nested_z_single_wavelength_v1'
    explicit = method=='direct_nested_assessment_v1'
    if single and (not is_single(config) or not np.array_equal(wavelengths,design_wavelengths(config))):
        raise ValueError('Single-wavelength characterization must match its design wavelength.')
    if explicit:
        expected_axis = np.asarray(value.get('assessment_wavelengths_m',[]),dtype=float)
        if (expected_axis.ndim!=1 or not len(expected_axis) or not np.all(np.isfinite(expected_axis))
                or np.any(np.diff(expected_axis)<=0) or np.any(expected_axis<config.device.wavelength_min_m)
                or np.any(expected_axis>config.device.wavelength_max_m)):
            raise ValueError('Malformed saved assessment wavelength request.')
        if config.characterization.wavelengths_m is not None and not np.array_equal(expected_axis,assessment_wavelengths(config)):
            raise ValueError('Assessment grid does not match the explicit characterization request.')
        if not np.allclose(wavelengths[[0,-1]],expected_axis[[0,-1]],rtol=0,atol=1e-15):
            raise ValueError('Assessment grid does not match the explicit characterization request.')
        if any(not np.any(np.isclose(wavelengths,w,rtol=0,atol=1e-15)) for w in expected_axis):
            raise ValueError('Assessment omitted a requested wavelength.')
    if endpoint_only and not np.array_equal(wavelengths,[config.device.wavelength_min_m,config.device.wavelength_max_m]):
        raise ValueError('Endpoint-only characterization contains other wavelengths.')
    wave_bounds = (expected_axis[[0,-1]] if explicit else
                   design_wavelengths(config)[[0,-1]] if single else
                   [config.device.wavelength_min_m, config.device.wavelength_max_m])
    for axis, bounds, minimum in ((z, [0, config.device.length_m],3),
                         (wavelengths, wave_bounds,1 if single or explicit else 2 if endpoint_only else 3)):
        if len(axis)<minimum or not np.all(np.isfinite(axis)) or np.any(np.diff(axis)<=0) or not np.allclose(axis[[0,-1]], bounds, rtol=0, atol=1e-15):
            raise ValueError('Invalid characterization grid')
    for state in ('cross', 'bar'):
        quality = validate_grid(decode_coefficients(value[state]), replace(solution, z_m=z, wavelengths_m=wavelengths), config)
        if value['validation']['status'] == 'passed' and not quality['passed']:
            raise ValueError('Passed characterization contains rejected coefficients')
    return True
