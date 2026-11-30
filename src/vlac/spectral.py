"""Explicit design wavelengths, distinct from material-table support and assessment."""
import numpy as np

SINGLE = 'single_wavelength_v1'
BAND = 'band_edges_v1'


def wavelength_from_nm(value):
    from decimal import Decimal
    return float(Decimal(str(value))*Decimal('1e-9'))


def design_wavelengths(config):
    d = getattr(config, 'device', config)
    return np.asarray([d.target_wavelength_m] if d.wavelength_policy == SINGLE else
                      [d.wavelength_min_m, d.wavelength_max_m], dtype=float)


def is_single(config):
    return getattr(config, 'device', config).wavelength_policy == SINGLE


def verification_wavelengths(config):
    waves = design_wavelengths(config)
    return waves if is_single(config) else np.unique(np.r_[waves, np.mean(waves)])


def wavelength_scope(config):
    if is_single(config):
        return f'single design wavelength {config.device.target_wavelength_m*1e9:g} nm; no bandwidth claim'
    return 'band edges only; interior wavelengths not checked'


def wavelength_check(config):
    return 'not_applicable_single_wavelength' if is_single(config) else 'band_edges_only_no_interior_check'


def spectral_identity(config):
    return {'policy': config.device.wavelength_policy,
            'design_wavelengths_m': design_wavelengths(config).tolist()}


def assessment_wavelengths(config):
    values = config.characterization.wavelengths_m
    return design_wavelengths(config) if values is None else np.asarray(values, dtype=float)


def require_design_grid(values, config):
    if not np.array_equal(np.asarray(values), design_wavelengths(config)):
        raise ValueError('Saved wavelength grid does not match the configured design wavelength policy.')


def interpolate_wavelengths(axis, values, query):
    """PCHIP for real spectral grids; identity only for a singleton axis."""
    from scipy.interpolate import PchipInterpolator
    axis, query = np.asarray(axis), np.asarray(query)
    if len(axis) == 1:
        if not np.array_equal(query, axis):
            raise ValueError('A single-wavelength dataset cannot predict another wavelength.')
        return np.asarray(values).copy()
    return PchipInterpolator(axis, values, axis=0)(query)
