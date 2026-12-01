"""Direct, tracked adaptive offset lookup; no surrogate optical coefficients.

Each geometry anchor owns a permitted interval and a sparse direct row. Missing
samples and rejected samples are distinct. Interpolation never crosses a rejected
sample. Published profile coefficients still come from direct FDE evaluation.
"""
import numpy as np

from .config import ADAPTIVE_OFFSETS
from .coupling_capacity import capacity_path
from .numerical_policies import offset_mask
from .spectral import design_wavelengths
from .sweep_anchored import coupling_row, interpolate_samples, monotone_path


class AdaptiveOffsets:
    def __init__(self, backend, config, bank, endpoint, widths, z, waves, state, save, note,
                 timed=lambda fn, samples: fn()):
        self.backend, self.config, self.bank, self.endpoint = backend, config, bank, endpoint
        self.widths, self.z, self.waves = np.asarray(widths), np.asarray(z), np.asarray(waves)
        self.state = state
        self.rows = state.setdefault('adaptive_offset_rows', {})
        self.save, self.note = save, note
        self.timed = timed
        g, o = config.geometry, config.optimizer
        self.bounds = g.d_c2c_input_m, g.d_c2c_output_m
        # Resolve the open signed half-interval at the configured finest candidate
        # spacing; never replace it by a subnormal "signed zero".
        self.resolution = (self.bounds[1]-self.bounds[0]) / (
            (o.sweep_samples_max-1)*o.sweep_interpolation_subdivisions)

    def permitted(self, j, points):
        points = np.asarray(points, float)
        allowed = offset_mask(self.config, self.z[[j]], points)[0]
        allowed &= (points >= self.bounds[0]) & (points <= self.bounds[1])
        if j in (0, len(self.z)-1):
            allowed &= points == self.bounds[0 if j == 0 else 1]
        return allowed

    def seed(self, j):
        if j in (0, len(self.z)-1):
            return np.array([self.bounds[0 if j == 0 else 1]])
        if self.z[j] == self.config.device.length_m/2:
            return np.array([0.])
        count = self.config.optimizer.adaptive_offset_initial_samples
        negative = self.z[j] < self.config.device.length_m/2
        bound = self.bounds[0 if negative else 1]
        near_zero = min(self.resolution, abs(bound)/(2*(count-1)))
        near_zero *= -1 if negative else 1
        # Nest ordinary seeds in the historical signed lattice where possible,
        # preserving exact binary coordinates for native raw-cache reuse.
        lattice = np.linspace(*self.bounds, 2*count-1)
        side = lattice[lattice < 0] if negative else lattice[lattice > 0]
        if len(side) != count-1:
            side = np.linspace(bound, 0., count)[:-1]
        return np.sort(np.r_[side, near_zero])

    def sample(self, j, additions):
        additions = np.asarray(additions, float)
        if not np.all(np.isfinite(additions)) or not self.permitted(j, additions).all():
            raise ValueError('Adaptive sampler attempted a forbidden offset.')
        old = self.rows.get(j)
        points = np.unique(np.r_[old['offsets'] if old is not None else [], additions])
        if len(points) > self.config.optimizer.sweep_samples_max:
            return False
        if old is not None and np.array_equal(points, old['offsets']):
            return False
        self.note(f'Adaptive coupling: anchor {j+1}/17, width={self.widths[j]*1e6:.6g} um; '
                  f'{len(points)} permitted signed offsets.')
        # Replay the complete ordered reference chain. Native raw packets remain
        # reusable, while rejected modes never become tracking references.
        values, rejected = self.timed(lambda: coupling_row(self.backend, self.config, self.bank, self.endpoint,
                                       self.widths[j], points, self.waves), len(points)*len(self.waves))
        self.rows[j] = {'offsets': points, 'values': values, 'rejected': rejected}
        self.save()
        return True

    def initialize(self):
        middle = int(np.flatnonzero(self.z == self.config.device.length_m/2)[0])
        for j in [middle, *[i for i in range(len(self.z)) if i != middle]]:
            self.sample(j, self.seed(j))

    def sample_round(self, proposals):
        """Commit a refinement round atomically; raw packets persist individually.

        On interruption the workflow reloads the preceding complete round. Replayed
        requests reuse native raw packets instead of granting extra refinement.
        """
        save = self.save
        self.save = lambda: None
        try:
            changed = False
            for j, points in proposals:
                changed |= self.sample(j, points)
            return changed
        finally:
            self.save = save

    def direct_table(self):
        offsets = np.unique(np.concatenate([self.rows[j]['offsets'] for j in range(len(self.z))]))
        values = np.full((len(self.z), len(self.waves), len(offsets)), np.nan+1j*np.nan)
        sampled = np.zeros((len(self.z), len(offsets)), bool)
        for j in range(len(self.z)):
            row = self.rows[j]
            indices = np.searchsorted(offsets, row['offsets'])
            values[j][:, indices] = row['values']
            sampled[j, indices] = True
        return offsets, values, sampled

    def measure_capacity(self):
        self.initialize()
        o, c = self.config.optimizer, self.config.convergence
        middle = int(np.flatnonzero(self.z == self.config.device.length_m/2)[0])
        phase = self.state.setdefault('adaptive_capacity_phase', {
            'iteration': 0, 'history': [], 'previous': None})
        if phase.get('report') is not None:
            return np.asarray(phase['report']['selection_table']['offset_m']), phase['report']
        history, previous, converged = phase['history'], phase['previous'], False
        for iteration in range(phase['iteration'], max(phase['iteration'], o.capacity_max_refinements)+1):
            offsets, values, sampled = self.direct_table()
            result = capacity_path(values, offsets, self.z, self.config)
            peak = float(np.min(self.rows[middle]['values'].real[:, 0]))
            if not np.isfinite(peak) or peak <= 0:
                raise ValueError('No usable real-target midpoint coupling sample.')
            change = None if previous is None else max(
                abs(result['capacity_rad_per_m']-previous[0])/previous[0],
                abs(peak-previous[1])/previous[1])
            record = {'iteration': iteration, 'offset_samples': len(offsets),
                      'direct_sample_slots': int(sampled.sum()*len(self.waves)),
                      'capacity_rad_per_m': result['capacity_rad_per_m'],
                      'midpoint_common_peak_rad_per_m': peak,
                      'relative_capacity_change': change}
            if history and history[-1]['iteration'] == iteration:
                history[-1] = record
            else:
                history.append(record)
            if change is not None and change <= self.config.device.grid_convergence_rtol:
                converged = True
                break
            if iteration >= o.capacity_max_refinements:
                break
            previous = result['capacity_rad_per_m'], peak
            proposals = []
            # Bracket each row's sampled peak, rather than applying a probe found
            # in one width row indiscriminately to every other width.
            for j in range(1, len(self.z)-1):
                row = self.rows[j]
                x, kappa = row['offsets'], row['values']
                valid = np.all(np.isfinite(kappa), axis=0)
                valid &= np.all(abs(kappa.imag) <= c.coefficient_atol_rad_per_m
                                + c.coefficient_rtol*abs(kappa.real), axis=0)
                common = np.where(valid, np.min(kappa.real, axis=0), -np.inf)
                if not np.isfinite(common).any():
                    continue
                p = int(np.argmax(common))
                probes = [(x[p]+x[n])/2 for n in (p-1, p+1)
                          if 0 <= n < len(x) and valid[p] and valid[n]]
                if probes:
                    proposals.append((j, probes))
            if not self.sample_round(proposals):
                break
            phase.update(iteration=iteration+1, previous=previous)
            self.save()
        report = dict(result, schema_version=1, converged=converged,
            stop_reason='sampled_peak_stability_passed' if converged else 'capacity_refinement_or_sample_limit',
            history=history, sampling_policy=ADAPTIVE_OFFSETS,
            coupling_branch_policy=self.config.solver.coupling_branch_policy,
            offset_policy=self.config.optimizer.offset_policy,
            midpoint_width_m=float(self.widths[middle]), midpoint_peak_offset_m=0.,
            midpoint_common_peak_rad_per_m=peak,
            midpoint_kappa_real_at_common_peak_rad_per_m=self.rows[middle]['values'].real[:, 0].tolist(),
            midpoint_kappa_imag_at_common_peak_rad_per_m=self.rows[middle]['values'].imag[:, 0].tolist(),
            wavelengths_m=self.waves.tolist(),
            imaginary_eligibility={'atol_rad_per_m': c.coefficient_atol_rad_per_m,
                                   'rtol': c.coefficient_rtol},
            scope='Sparse direct permitted-offset capacity; scoped sampled stability, not a global peak, exact reachability, transverse convergence or physical validation.',
            selection_table=self.evidence_table())
        phase['report'] = report
        self.save()
        return offsets, report

    def evidence_table(self):
        offsets, values, sampled = self.direct_table()
        return {'anchor_z_m': self.z.tolist(), 'width_m': self.widths.tolist(),
                'offset_m': offsets.tolist(), 'kappa_real_rad_per_m': values.real.tolist(),
                'kappa_imag_rad_per_m': values.imag.tolist(), 'direct_sample_mask': sampled.tolist()}

    def select(self, target, scale):
        offsets, values, _ = self.direct_table()
        o = self.config.optimizer
        candidates = np.unique(np.r_[np.linspace(*self.bounds,
            (o.sweep_samples_max-1)*o.sweep_interpolation_subdivisions+1), offsets])
        # Inverse linear/complex-secant predictions within valid brackets.
        # Direct checks below, not these predictions, decide table adequacy.
        inverse = []
        for j in range(len(self.z)):
            x, k = self.rows[j]['offsets'], self.rows[j]['values']
            for p in range(len(x)-1):
                if not np.isfinite(k[:, p:p+2]).all():
                    continue
                change = k[:, p+1]-k[:, p]
                moving = abs(change) > 0
                fraction = np.real((target[j]-k[moving, p])*np.conj(change[moving]))/abs(change[moving])**2
                inverse.extend((x[p]+np.clip(fraction, 0, 1)*(x[p+1]-x[p])).tolist())
        candidates = np.unique(np.r_[candidates, inverse])
        predictions = np.array([interpolate_samples(self.rows[j]['offsets'],
            self.rows[j]['values'], candidates) for j in range(len(self.z))])
        costs = np.max(abs(predictions-target[:, None, None]), axis=1)/scale
        costs[~np.isfinite(costs)] = np.inf
        costs = np.where(offset_mask(self.config, self.z, candidates), costs, np.inf)
        indices = monotone_path(costs, candidates, self.z, o.maximum_slope_m_per_m)
        selected = candidates[indices]
        chosen = np.array([predictions[j, :, indices[j]] for j in range(len(self.z))]).T
        return selected, chosen, offsets, values

    def refine_targets(self, selected):
        proposals = []
        for j, point in enumerate(selected):
            x = self.rows[j]['offsets']
            p = np.searchsorted(x, point)
            additions = [point]
            if 0 < p < len(x) and point != x[p]:
                additions.append((x[p-1]+x[p])/2)
            # At most two new direct points per target interval per refinement.
            proposals.append((j, additions))
        return self.sample_round(proposals)

    def summary(self):
        offsets, values, sampled = self.direct_table()
        return {'policy': ADAPTIVE_OFFSETS, 'open_interval_resolution_m': self.resolution,
                'direct_sample_slots': int(sampled.sum()*len(self.waves)),
                'row_sample_counts': [len(self.rows[j]['offsets']) for j in range(len(self.z))],
                'forbidden_sample_slots': int(np.sum(sampled & ~offset_mask(self.config, self.z, offsets))),
                'rejected_sample_slots': int(np.sum(sampled[:, None, :] & ~np.isfinite(values))),
                'counts_are_not_fresh_fde_calls': True, 'direct_table': self.evidence_table()}


def validate_direct_table(table, config, widths, z):
    """Reject forbidden, relabeled or purportedly direct interpolated samples."""
    x = np.asarray(table['offset_m'], float)
    mask = np.asarray(table['direct_sample_mask'])
    values = (np.asarray(table['kappa_real_rad_per_m'], float)
              + 1j*np.asarray(table['kappa_imag_rad_per_m'], float))
    if (not np.array_equal(table['width_m'], widths) or not np.array_equal(table['anchor_z_m'], z)
            or x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0)
            or mask.dtype.kind != 'b' or mask.shape != (len(z), len(x))
            or values.shape != (len(z), len(design_wavelengths(config)), len(x))
            or np.any(mask.sum(axis=1) < 1)
            or np.any(mask.sum(axis=1) > config.optimizer.sweep_samples_max)
            or x[0] != config.geometry.d_c2c_input_m or x[-1] != config.geometry.d_c2c_output_m):
        raise ValueError('Malformed direct adaptive sampling evidence.')
    z = np.asarray(z)
    permitted = offset_mask(config, z, x)
    permitted[0] &= x == config.geometry.d_c2c_input_m
    permitted[-1] &= x == config.geometry.d_c2c_output_m
    if np.any(mask & ~permitted) or np.any(np.isfinite(values) & ~mask[:, None, :]):
        raise ValueError('Adaptive evidence contains a forbidden or unmeasured optical sample.')
    return x, values, mask


def validate_sampling(evidence, config, solution):
    if evidence is None or evidence.get('policy') != ADAPTIVE_OFFSETS:
        raise ValueError('Missing original adaptive sampling evidence.')
    x, values, mask = validate_direct_table(evidence['direct_table'], config,
                                           solution.w1_control_m, solution.anchor_z_m)
    resolution = (config.geometry.d_c2c_output_m-config.geometry.d_c2c_input_m)/(
        (config.optimizer.sweep_samples_max-1)*config.optimizer.sweep_interpolation_subdivisions)
    if (evidence.get('open_interval_resolution_m') != resolution
            or evidence.get('direct_sample_slots') != int(mask.sum()*len(solution.wavelengths_m))
            or evidence.get('row_sample_counts') != mask.sum(axis=1).tolist()
            or evidence.get('forbidden_sample_slots') != 0
            or evidence.get('rejected_sample_slots') != int(np.sum(mask[:, None, :] & ~np.isfinite(values)))):
        raise ValueError('Adaptive sampling counts or resolution disagree with direct evidence.')
    predicted = np.array([interpolate_samples(x[mask[j]], values[j][:, mask[j]],
        [solution.d_c2c_control_m[j]])[:, 0] for j in range(len(mask))]).T
    saved = (np.asarray(evidence['selected_prediction_real_rad_per_m'])
             + 1j*np.asarray(evidence['selected_prediction_imag_rad_per_m']))
    if saved.shape != predicted.shape or not np.allclose(saved, predicted, rtol=1e-12, atol=1e-8):
        raise ValueError('Adaptive selected predictions disagree with their direct lookup rows.')
    indices = [int(np.argmin(abs(solution.z_m-position))) for position in solution.anchor_z_m]
    actual = np.array([[row[i].kappa for i in indices] for row in solution.cross_coefficients])
    scale = solution.target_spec['kappa_max_rad_per_m'] if solution.target_spec else (
        np.max(solution.kappa_target_rad_per_m))
    error = float(np.max(abs(actual-predicted))/scale)
    stage = solution.sweep_report['stages']['coupling']
    if (not np.isclose(stage.get('table_error', np.nan), error, rtol=1e-9, atol=1e-7)
            or stage.get('table_converged') != (error <= config.device.grid_convergence_rtol)):
        raise ValueError('Adaptive table error disagrees with the direct profile coefficients.')
