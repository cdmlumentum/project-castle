"""Versioned Blackman amplitudes; optical coefficients are never rescaled."""
import math
import warnings
import numpy as np

FIXED = 'fixed_ratio_blackman_v1'
FEASIBLE = 'feasible_kappa_blackman_v1'


def specification(delta_scale, *, policy=FIXED, requested_ratio=.5, capacity=None):
    if not math.isfinite(delta_scale) or delta_scale <= 0:
        raise ValueError('Blackman detuning amplitude must be finite and positive.')
    if policy not in {FIXED, FEASIBLE}:
        raise ValueError('Unknown Blackman target policy.')
    if isinstance(requested_ratio,bool) or not math.isfinite(requested_ratio) or requested_ratio <= 0:
        raise ValueError('Requested kappa/detuning ratio must be finite and positive.')
    requested = delta_scale*requested_ratio
    if not math.isfinite(requested):
        raise ValueError('Requested coupling amplitude is non-finite.')
    if policy == FIXED:
        if requested_ratio != .5 or capacity is not None:
            raise ValueError('The historical fixed-ratio policy requires ratio 0.5 and no capacity.')
        used = requested
    else:
        if capacity is None or not math.isfinite(capacity) or capacity <= 0:
            raise ValueError('No positive, finite sampled coupling capacity is available.')
        used = min(requested, capacity)
    return {'schema_version': 1, 'policy': policy, 'delta_beta_max_rad_per_m': float(delta_scale),
            'requested_kappa_over_delta': float(requested_ratio),
            'requested_kappa_max_rad_per_m': float(requested),
            'capacity_rad_per_m': None if capacity is None else float(capacity),
            'kappa_max_rad_per_m': float(used), 'used_kappa_over_delta': float(used/delta_scale),
            'ratio_shortfall': bool(used < requested*(1-1e-12))}


def resolve(delta_scale, value=None):
    """Missing metadata means historical targets, never inferred new physics."""
    if value is None:
        return specification(delta_scale)
    if not isinstance(value,dict) or not {'policy','requested_kappa_over_delta','capacity_rad_per_m'} <= value.keys():
        raise ValueError('Malformed Blackman target specification.')
    expected = specification(delta_scale, policy=value['policy'],
        requested_ratio=value['requested_kappa_over_delta'], capacity=value['capacity_rad_per_m'])
    if value != expected:
        raise ValueError('Saved Blackman target specification is inconsistent.')
    return expected


def coupling_scale(delta_scale, value=None):
    return resolve(delta_scale, value)['kappa_max_rad_per_m']


def notify(value, progress=None):
    if value is not None and value['ratio_shortfall']:
        message = (f"Coupling capacity shortfall: requested kappa/delta={value['requested_kappa_over_delta']:.6g} "
                   f"(kappa={value['requested_kappa_max_rad_per_m']:.6g} rad/m); "
                   f"sampled capacity={value['capacity_rad_per_m']:.6g} rad/m. "
                   f"Proceeding with kappa={value['kappa_max_rad_per_m']:.6g} rad/m, "
                   f"ratio={value['used_kappa_over_delta']:.6g}. "
                   'The original ratio is unmet; switching performance is not established.')
        warnings.warn(message, UserWarning, stacklevel=2)
        if progress:
            progress.note(message, force=True)


def adiabatic_summary(coefficients, z_m):
    """A real two-mode diagnostic only, not a pass criterion for complex optics."""
    rows = []
    for row in coefficients:
        delta = np.asarray([c.delta_beta for c in row])
        kappa = np.asarray([c.kappa for c in row])
        gap = np.sqrt(delta.real**2+4*kappa.real**2)
        numerator = abs(delta.real*np.gradient(kappa.real, z_m)-kappa.real*np.gradient(delta.real, z_m))
        proxy = np.divide(numerator, gap**3, out=np.full_like(gap, np.inf), where=gap>0)
        rows.append({'minimum_real_model_gap_rad_per_m': float(gap.min()),
                     'maximum_real_model_adiabatic_parameter': float(proxy.max()),
                     'maximum_abs_imaginary_delta_rad_per_m': float(abs(delta.imag).max()),
                     'maximum_abs_imaginary_kappa_rad_per_m': float(abs(kappa.imag).max())})
    return {'scope': 'Sampled finite-difference real two-mode proxy; not a complex-mode adiabatic theorem or performance acceptance test.',
            'physical_device_validated': False, 'by_wavelength': rows}
