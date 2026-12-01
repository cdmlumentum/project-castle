"""Named coupling-root and signed-offset alternatives; all coordinates are SI."""
import numpy as np

PRINCIPAL_ROOT = 'principal_positive_root_v1'
CONTINUED_ROOT = 'continued_complex_v1'
SIGNED_OFFSETS = 'midpoint_signed_offset_v1'
UNRESTRICTED_OFFSETS = 'unrestricted_v1'


def coupling_root(squared, previous=None, policy=PRINCIPAL_ROOT):
    root = complex(np.sqrt(complex(squared)))
    if policy == PRINCIPAL_ROOT:
        # A complex value is not ordered: "positive" means Re >= 0, then
        # Im >= 0 on the imaginary axis. Never take abs or clip squared.
        if root.real < 0 or (root.real == 0 and root.imag < 0):
            root = -root
    elif policy == CONTINUED_ROOT:
        if previous is not None and abs(-root-previous) < abs(root-previous):
            root = -root
        elif previous is None and (root.real < -1e-12 or (abs(root.real) <= 1e-12 and root.imag < 0)):
            root = -root
    else:
        raise ValueError('Unknown coupling branch policy.')
    return root


def offset_mask(config, z, offsets):
    """Admissible offsets at every z, shared by capacity and fitting."""
    z, offsets = np.asarray(z), np.asarray(offsets)
    policy = config.optimizer.offset_policy
    if policy == UNRESTRICTED_OFFSETS:
        return np.ones((len(z), len(offsets)), dtype=bool)
    if policy != SIGNED_OFFSETS:
        raise ValueError('Unknown offset policy.')
    midpoint = config.device.length_m/2
    middle = z == midpoint
    return np.where(middle[:, None], offsets[None, :] == 0,
                    np.where(z[:, None] < midpoint, offsets[None, :] < 0, offsets[None, :] > 0))


def validate_offset_profile(config, profile):
    if config.optimizer.offset_policy == UNRESTRICTED_OFFSETS:
        return
    from .geometry import AnchoredProfile
    if not isinstance(profile, AnchoredProfile):
        raise ValueError('Signed offsets require an anchored PCHIP geometry.')
    z, values = profile.z_m, profile.values
    midpoint = config.device.length_m/2
    if not np.any(z == midpoint):
        raise ValueError('Signed offsets require an exact midpoint anchor.')
    if (not np.all(np.diag(offset_mask(config, z, values))) or np.any(np.diff(values) < 0)
            or values[0] != config.geometry.d_c2c_input_m or values[-1] != config.geometry.d_c2c_output_m):
        raise ValueError('Offset profile violates the midpoint signed-offset policy.')
    # Monotone PCHIP cannot overshoot an interval. Strictly signed anchors and
    # exactly one zero at L/2 establish the signs on the continuous geometry.


def require_principal_coefficients(values, config):
    """Reject relabeled derived tables/grids without altering their values."""
    if config.solver.coupling_branch_policy == PRINCIPAL_ROOT:
        values = np.asarray(values, complex)
        finite = np.isfinite(values)
        if np.any(finite & ((values.real < 0) | ((values.real == 0) & (values.imag < 0)))):
            raise ValueError('Coupling coefficients violate the positive-root policy.')
