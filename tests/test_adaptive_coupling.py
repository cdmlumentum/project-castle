"""Adaptive sampling contracts use explicitly SYNTHETIC optical fixtures."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vlac.adaptive_coupling import AdaptiveOffsets
from vlac.block_io import physics_signature, validate_solution, write_artifact, load_block
from vlac.config import ADAPTIVE_OFFSETS, config_from_dict
from vlac.numerical_policies import SIGNED_OFFSETS, offset_mask
from vlac.optimize import optimize_profiles
from vlac.profiles import evaluate_design_profiles
from vlac.targets import FEASIBLE
from vlac.tracking import CandidateRejected
import test_sequential_anchors as fixtures


class AdaptiveCouplingTests(unittest.TestCase):
    def setUp(self):
        f = fixtures.SequentialAnchorTests()
        f.setUp()
        self.config, self.endpoint, self.backend, self.bank = f.config, f.endpoint, f.backend, f.bank
        o = self.config.optimizer
        o.coupling_sampling = ADAPTIVE_OFFSETS
        o.offset_policy = SIGNED_OFFSETS
        o.target_policy = FEASIBLE
        o.capacity_max_refinements = 1
        o.sweep_samples_max = 65
        o.sweep_offset_samples = 17

    def run_fit(self, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            return optimize_profiles(self.backend, self.config, self.bank, self.endpoint, **kwargs)

    def table(self, state=None):
        z = np.linspace(0, self.config.device.length_m, 17)
        return AdaptiveOffsets(self.backend, self.config, self.bank, self.endpoint,
            np.linspace(self.endpoint.w1_input_m, self.endpoint.w1_output_m, 17),
            z, np.array(self.endpoint.wavelengths_m), {} if state is None else state, lambda: None, lambda _: None)

    def test_only_permitted_offsets_and_fixed_endpoints_are_solved(self):
        table = self.table()
        table.measure_capacity()
        for j, row in table.rows.items():
            self.assertTrue(table.permitted(j, row['offsets']).all())
        self.assertEqual(table.rows[0]['offsets'].tolist(), [-8e-6])
        self.assertEqual(table.rows[8]['offsets'].tolist(), [0.])
        self.assertEqual(table.rows[16]['offsets'].tolist(), [8e-6])
        # Unique widths identify the requesting anchor, including recovery work.
        for geometry, wavelength, _ in self.backend.calls:
            j = np.flatnonzero(table.widths == geometry.w1_m)[0]
            self.assertTrue(table.permitted(j, [geometry.d_c2c_m])[0])
        self.assertEqual(table.summary()['forbidden_sample_slots'], 0)
        self.assertLess(table.summary()['direct_sample_slots'], 17*17*len(table.waves))

    def test_complete_fit_keeps_17_geometry_and_33_direct_checks_and_handoff(self):
        result = self.run_fit()
        self.assertEqual(len(result.anchor_z_m), 17)
        self.assertEqual(len(result.z_m), 33)
        self.assertTrue(np.diag(offset_mask(self.config, result.anchor_z_m, result.d_c2c_control_m)).all())
        validate_solution(result, self.endpoint, self.config)
        with tempfile.TemporaryDirectory() as folder:
            write_artifact(folder, 2, self.config, self.endpoint, solution=result)
            _, loaded, _, _ = load_block(folder, 2, self.config)
            np.testing.assert_array_equal(loaded.d_c2c_control_m, result.d_c2c_control_m)
            legacy = copy.deepcopy(self.config)
            legacy.optimizer.coupling_sampling = 'full_offset_rows_v1'
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                load_block(folder, 2, legacy)
        np.testing.assert_array_equal(result.w1_control_m,
            result.sweep_report['stages']['width']['selected_width_m'])

    def test_adaptive_policy_does_not_change_endpoint_identity_or_legacy_defaults(self):
        raw = self.config.as_dict()
        raw['optimizer'].pop('coupling_sampling')
        raw['optimizer'].pop('adaptive_offset_initial_samples')
        legacy = config_from_dict(raw)
        self.assertEqual(legacy.optimizer.coupling_sampling, 'full_offset_rows_v1')
        self.assertEqual(physics_signature(legacy, 1), physics_signature(self.config, 1))
        self.assertNotEqual(physics_signature(legacy, 2), physics_signature(self.config, 2))

    def test_target_refinement_adds_direct_bracket_points_without_forbidden_queries(self):
        table = self.table()
        table.initialize()
        selected = np.array([row['offsets'][0] if j in (0, 8, 16)
            else np.mean(row['offsets'][1:3]) for j, row in sorted(table.rows.items())])
        self.assertTrue(table.refine_targets(selected))
        for j, point in enumerate(selected):
            self.assertIn(point, table.rows[j]['offsets'])
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            table.sample(1, [0.])

    def test_rejected_sample_splits_interpolation_and_cannot_establish_capacity(self):
        table = self.table()
        table.initialize()
        row = table.rows[4]
        row['values'][:, 2] = np.nan
        # Exercise the same row interpolation primitive used by target selection.
        from vlac.sweep_anchored import interpolate_samples
        probes = (row['offsets'][1:3]+row['offsets'][2:4])/2
        self.assertTrue(np.isnan(interpolate_samples(row['offsets'], row['values'], probes)).all())
        table.rows[8]['values'][:] = 1j*100.
        with self.assertRaises(ValueError):
            table.measure_capacity()

    def test_completed_rows_resume_without_repeating_their_backend_calls(self):
        state = {}
        table = self.table(state)
        table.initialize()
        before = len(self.backend.calls)
        self.table(state).initialize()
        self.assertEqual(len(self.backend.calls), before)

    def test_interrupted_disk_checkpoint_resumes_frozen_widths_and_completed_rows(self):
        original = self.backend.evaluate_coefficients
        count = 0
        def interrupted(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 19:
                raise RuntimeError('SYNTHETIC interruption')
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(self.backend, 'evaluate_coefficients', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    self.run_fit(checkpoint_dir=folder)
            self.assertTrue(list(Path(folder).glob('sequential_17_anchors-*.checkpoint')))
            before = len(self.backend.calls)
            resumed = self.run_fit(checkpoint_dir=folder)
            resumed_calls = len(self.backend.calls)-before
            self.backend.calls.clear()
            cold = self.run_fit()
            self.assertLess(resumed_calls, len(self.backend.calls))
            np.testing.assert_array_equal(resumed.d_c2c_control_m, cold.d_c2c_control_m)
            self.assertEqual(resumed.sweep_report['stages']['width']['freeze_id'],
                             cold.sweep_report['stages']['width']['freeze_id'])

    def test_native_raw_keys_still_match_full_row_policy(self):
        from vlac.native_backend import NativeLumapiBackend
        from vlac.geometry import make_geometry
        legacy = copy.deepcopy(self.config)
        legacy.optimizer.coupling_sampling = 'full_offset_rows_v1'
        geometry = make_geometry(self.config.geometry, w1_m=1.3e-6, h_gap_m=1e-6,
            h_rib_m=175e-9, d_c2c_m=-1e-6, state='cross', liquid_index=1.55)
        with NativeLumapiBackend(self.config) as a, NativeLumapiBackend(legacy) as b:
            for upper, lower in ((1,0),(0,1),(1,1)):
                self.assertEqual(a._raw_key(a._raw_request(geometry,1.31e-6,upper,lower)),
                                 b._raw_key(b._raw_request(geometry,1.31e-6,upper,lower)))

    def test_interrupted_peak_round_does_not_gain_extra_refinements_on_resume(self):
        from vlac.checkpoints import Checkpoint
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Checkpoint(folder, 'SYNTHETIC adaptive', 'one')
            state = {}
            table = self.table(state)
            table.save = lambda: checkpoint.save(state)
            table.initialize()
            counts = table.summary()['row_sample_counts']
            original = self.backend.evaluate_coefficients
            count = 0
            def interrupted(*args, **kwargs):
                nonlocal count
                count += 1
                if count == 15:
                    raise RuntimeError('SYNTHETIC peak interruption')
                return original(*args, **kwargs)
            with patch.object(self.backend, 'evaluate_coefficients', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'peak interruption'):
                    table.measure_capacity()
            restored = checkpoint.load()
            resumed = self.table(restored)
            resumed.save = lambda: checkpoint.save(restored)
            self.assertEqual(resumed.summary()['row_sample_counts'], counts)
            _, evidence = resumed.measure_capacity()
            self.assertLessEqual(max(h['iteration'] for h in evidence['history']),
                                 self.config.optimizer.capacity_max_refinements)
            before = len(self.backend.calls)
            self.table(checkpoint.load()).measure_capacity()
            self.assertEqual(len(self.backend.calls), before)

    def test_completed_target_round_keeps_its_refinement_number_after_interruption(self):
        from vlac.checkpoints import decode
        self.backend.curved = True
        self.config.optimizer.max_grid_refinements = 1
        self.config.device.grid_convergence_rtol = .001
        count = 0
        def interrupted(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 3:
                raise RuntimeError('SYNTHETIC profile interruption')
            return evaluate_design_profiles(*args, **kwargs)
        with tempfile.TemporaryDirectory() as folder:
            with patch('vlac.sequential_anchors.evaluate_design_profiles', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'profile interruption'):
                    self.run_fit(checkpoint_dir=folder)
            data = next(Path(folder).glob('sequential_17_anchors-*.checkpoint')).read_bytes()
            state = decode(data.split(b'\n', 1)[1])
            self.assertEqual(state['adaptive_offset_refinement'], 1)
            result = self.run_fit(checkpoint_dir=folder)
            self.assertEqual([h['refinement'] for h in result.optimizer_history], [0,1])
            cold = self.run_fit()
            np.testing.assert_array_equal(result.d_c2c_control_m, cold.d_c2c_control_m)

    def test_complex_residual_and_row_caps_are_not_silently_relaxed(self):
        self.backend.imaginary = .1
        result = self.run_fit()
        kappa = np.array([[c.kappa for c in row] for row in result.cross_coefficients])
        self.assertGreater(abs(kappa.imag).max(), .01)
        expected = np.max(abs(kappa-result.kappa_target_rad_per_m))/result.target_spec['kappa_max_rad_per_m']
        self.assertAlmostEqual(result.sweep_report['stages']['validation']['objectives']['kappa'], expected)
        self.config.optimizer.sweep_samples_max = 5
        self.config.optimizer.sweep_offset_samples = 5
        self.config.optimizer.sweep_width_samples = 5
        table = self.table()
        _, evidence = table.measure_capacity()
        self.assertFalse(evidence['converged'])
        self.assertLessEqual(max(table.summary()['row_sample_counts']), 5)

    def test_asymmetric_narrow_permitted_interval_stays_inside_bounds(self):
        self.config.geometry.d_c2c_input_m = -1e-10
        table = self.table()
        for j in range(17):
            self.assertTrue(table.permitted(j, table.seed(j)).all())

    def test_standard_seeds_reuse_exact_historical_offset_coordinates(self):
        from vlac.sweep_anchored import signed_offset_grid
        table = self.table()
        historical = signed_offset_grid(-8e-6, 8e-6, 17)
        for j in range(1, 16):
            if j == 8:
                continue
            seed = table.seed(j)
            self.assertEqual(sum(point in historical for point in seed), 4)

    def test_tracking_recovery_bridges_remain_in_the_permitted_half(self):
        original = self.backend.evaluate_coefficients
        attempted = []
        def limited_step(geometry, wavelength, **kwargs):
            attempted.append(geometry)
            refs = kwargs.get('references', ())
            if refs and abs(geometry.d_c2c_m-refs[0].offset) > 1.1e-6:
                raise CandidateRejected('SYNTHETIC coarse tracking step')
            coefficient, ref = original(geometry, wavelength, **kwargs)
            ref.offset = geometry.d_c2c_m
            return coefficient, ref
        table = self.table()
        with patch.object(self.backend, 'evaluate_coefficients', side_effect=limited_step):
            table.initialize()
        self.assertGreater(len(attempted), 73*len(table.waves))
        for geometry in attempted:
            j = np.flatnonzero(table.widths == geometry.w1_m)[0]
            self.assertTrue(table.permitted(j, [geometry.d_c2c_m])[0])

    def test_hard_budget_during_mandatory_work_propagates_as_incomplete(self):
        from vlac.runtime import BudgetExceeded
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(self.backend, 'evaluate_coefficients',
                              side_effect=BudgetExceeded('SYNTHETIC hard cap')):
                with self.assertRaises(BudgetExceeded):
                    self.run_fit(checkpoint_dir=folder)
            self.assertFalse(Path(folder, 'block2_result.json').exists())

    def test_initial_synthetic_request_count_is_73_instead_of_289_per_wavelength(self):
        table = self.table()
        table.initialize()
        self.assertEqual(len(self.backend.calls), 73*len(table.waves))
        self.backend.calls.clear()
        from vlac.sweep_anchored import coupling_row
        for width in table.widths:
            coupling_row(self.backend, self.config, self.bank, self.endpoint,
                         width, np.linspace(-8e-6,8e-6,17), table.waves)
        self.assertEqual(len(self.backend.calls), 289*len(table.waves))

    def test_bar_handoff_preserves_sparse_sampling_and_the_frozen_geometry(self):
        from vlac.blocks import run_bar
        result = self.run_fit()
        self.config.characterization.enabled = False
        with tempfile.TemporaryDirectory() as folder:
            with patch('vlac.blocks.export_profiles', return_value={}):
                _, artifact = run_bar(self.backend, self.config, self.bank, self.endpoint, result, folder)
            _, loaded, _, _ = load_block(folder, 3, self.config)
            np.testing.assert_array_equal(loaded.anchor_z_m, result.anchor_z_m)
            np.testing.assert_array_equal(loaded.w1_control_m, result.w1_control_m)
            np.testing.assert_array_equal(loaded.d_c2c_control_m, result.d_c2c_control_m)
            self.assertEqual(loaded.target_spec, result.target_spec)
            from vlac.block_io import clean
            self.assertEqual(clean(loaded.sweep_report['coupling_sampling']),
                             clean(result.sweep_report['coupling_sampling']))

    def test_cli_applies_adaptive_sampling_controls_and_publishes_direct_evidence(self):
        from vlac import cli
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'config.json'
            raw = self.config.as_dict()
            raw['project_root'] = str(fixtures.ROOT)
            path.write_text(json.dumps(raw))
            write_artifact(root/'endpoint', 1, self.config, self.endpoint)
            with patch('vlac.cli._backend', return_value=contextlib.nullcontext(self.backend)), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = cli.main(['block2', '--config', str(path), '--endpoint-dir', str(root/'endpoint'),
                    '--out', str(root/'profile'), '--coupling-sampling', ADAPTIVE_OFFSETS,
                    '--adaptive-offset-initial-samples', '3', '--max-refinements', '0'])
            self.assertEqual(code, 0)
            config = copy.deepcopy(self.config)
            config.optimizer.adaptive_offset_initial_samples = 3
            _, result, _, _ = load_block(root/'profile', 2, config)
            self.assertEqual(result.sweep_report['initial_workload']['initial_coupling_table_slots'],
                             45*len(result.wavelengths_m))

    def test_forbidden_or_relabelled_direct_evidence_is_rejected(self):
        result = self.run_fit()
        for change in ('mask', 'prediction', 'policy', 'error'):
            bad = copy.deepcopy(result)
            evidence = bad.sweep_report['coupling_sampling']
            if change == 'mask':
                table = evidence['direct_table']
                table['direct_sample_mask'][0][-1] = True
            elif change == 'prediction':
                evidence['selected_prediction_real_rad_per_m'][0][8] += 100.
            elif change == 'policy':
                evidence['policy'] = 'full_offset_rows_v1'
            else:
                bad.sweep_report['stages']['coupling']['table_error'] += .1
            with self.assertRaises(ValueError):
                validate_solution(bad, self.endpoint, self.config)

    def test_curved_optics_refines_targets_and_preserves_independent_dense_checks(self):
        self.backend.curved = True
        self.config.optimizer.max_grid_refinements = 2
        self.config.device.z_samples_max = 129
        self.config.device.grid_convergence_rtol = .001
        result = self.run_fit()
        self.assertGreater(len(result.optimizer_history), 1)
        self.assertGreaterEqual(len(result.z_m), 33)
        validate_solution(result, self.endpoint, self.config)


if __name__ == '__main__':
    unittest.main()
