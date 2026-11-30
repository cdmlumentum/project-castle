"""Mandatory 17-knot stages; every optical fixture is explicitly SYNTHETIC."""
import contextlib
import copy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from vlac import cli
from vlac.block_io import load_block, write_artifact, validate_solution, physics_signature, digest
from vlac.blocks import profile_report, run_bar
from vlac.config import load_config, config_from_dict, SEQUENTIAL_ANCHORS
from vlac.geometry import solution_profiles
from vlac.materials import build_material_bank
from vlac.modes import extract_coupling
from vlac.optimize import optimize_profiles
from vlac.profiles import evaluate_design_profiles, minimax_objective
from vlac.runtime import BudgetExceeded
from vlac.sequential_anchors import component_objectives, width_identity
from vlac.targets import FEASIBLE
import test_sweep_anchored as fixtures
import test_feasible_targets as capacity_fixtures

ROOT = Path(__file__).resolve().parents[1]


class SequentialAnchorTests(unittest.TestCase):
    def setUp(self):
        f = fixtures.SweepTests(); f.setUp()
        self.config, self.endpoint, self.backend = f.config, f.endpoint, f.backend
        self.config.optimizer.method = SEQUENTIAL_ANCHORS
        self.config.device.z_samples_initial = 17
        self.config.device.z_samples_max = 33
        self.config.optimizer.max_grid_refinements = 0
        self.bank = build_material_bank(self.config)

    def run_fit(self, **kwargs):
        with patch('vlac.optimize.minimize', side_effect=AssertionError('Joint optimizer called')):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                return optimize_profiles(self.backend, self.config, self.bank, self.endpoint, **kwargs)

    def test_defaults_require_17_knots_and_legacy_loading_is_unchanged(self):
        for name in ('default.json', 'native.json', 'native_sequential_17.json'):
            c = load_config(ROOT/'config'/name)
            self.assertEqual(c.optimizer.method, SEQUENTIAL_ANCHORS)
            self.assertEqual(c.device.z_samples_initial, 17)
            self.assertEqual(c.optimizer.target_policy, FEASIBLE)
        self.assertEqual(config_from_dict({}).optimizer.method, 'bounded_powell')
        self.assertEqual(load_config(ROOT/'config/native_sweep.json').optimizer.method, 'sweep_anchored_v1')
        self.config.device.z_samples_initial = 5
        with self.assertRaisesRegex(ValueError, 'z_samples_initial=17'):
            self.config.validate()
        self.config.device.z_samples_initial = 17
        self.config.device.z_samples_max = 17
        with self.assertRaisesRegex(ValueError, 'z_samples_max>=33'):
            self.config.validate()

    def test_mandatory_17_geometry_and_33_direct_locations_with_separate_objectives(self):
        with patch('vlac.sequential_anchors.minimax_objective', wraps=minimax_objective) as combined:
            result = self.run_fit()
        self.assertEqual(combined.call_count, 1)  # Reporting after both selections, never a search objective.
        self.assertEqual(len(result.anchor_z_m), 17)
        self.assertEqual(len(result.z_m), 33)
        width, offset = solution_profiles(self.config, result)
        np.testing.assert_array_equal(width(result.anchor_z_m), result.w1_control_m)
        np.testing.assert_array_equal(offset(result.anchor_z_m), result.d_c2c_control_m)
        stages = result.sweep_report['stages']
        self.assertEqual(stages['width']['status'], 'frozen')
        self.assertTrue(stages['coupling']['width_frozen_during_offset_fit'])
        self.assertEqual(stages['coupling']['frozen_width_id'], width_identity(result.anchor_z_m, result.w1_control_m))
        self.assertAlmostEqual(result.objective, max(stages['validation']['objectives'].values()))
        self.assertEqual({w for _,w,_ in self.backend.calls}, {1.26e-6, 1.34e-6})
        validate_solution(result, self.endpoint, self.config)

    def test_width_table_sampling_count_is_independent_of_17_geometry_anchors(self):
        for count in (3, 9, 33):
            self.config.optimizer.sweep_width_samples = count
            self.config.optimizer.sweep_samples_max = 65
            result = self.run_fit()
            width = result.sweep_report['stages']['width']
            self.assertEqual(len(width['sweep_width_m']), count)
            self.assertEqual(np.asarray(width['isolated_delta_real_rad_per_m']).shape, (2,count))
            self.assertEqual(len(result.w1_control_m), 17)

    def test_resume_after_coupling_interruption_does_not_repeat_width_optimization(self):
        original = self.backend.evaluate_coefficients
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(self.backend, 'evaluate_coefficients', side_effect=BudgetExceeded('SYNTHETIC cap')):
                with self.assertRaises(BudgetExceeded):
                    self.run_fit(checkpoint_dir=folder)
            before = len(self.backend.bare.isolated_calls)
            with patch.object(self.backend, 'evaluate_coefficients', side_effect=original):
                resumed = self.run_fit(checkpoint_dir=folder)
            self.assertEqual(len(self.backend.bare.isolated_calls), before)
            self.assertEqual(len(resumed.anchor_z_m), 17)
            self.assertTrue(list(Path(folder).glob('sequential_17_anchors-*.checkpoint')))

    def test_coefficient_refinement_keeps_both_geometry_curves_fixed(self):
        self.config.optimizer.max_grid_refinements = 1
        self.config.device.z_samples_max = 65
        geometries = []
        def evaluate(*args, **kwargs):
            geometries.append((np.asarray(args[4]).copy(), np.asarray(args[5]).copy(), np.asarray(args[6]).copy()))
            return evaluate_design_profiles(*args, **kwargs)
        with patch('vlac.sequential_anchors.evaluate_design_profiles', side_effect=evaluate), \
             patch('vlac.sequential_anchors._axis_validation_errors', return_value=1.):
            result = self.run_fit()
        self.assertEqual(len(result.z_m), 65)
        self.assertEqual(len(result.anchor_z_m), 17)
        for w, dc, _ in geometries:
            np.testing.assert_array_equal(w, result.w1_control_m)
            np.testing.assert_array_equal(dc, result.d_c2c_control_m)
        self.assertFalse(result.grid_converged)
        self.assertEqual(result.grid_convergence_history[-1]['stop_reason'], 'coefficient_refinement_or_sample_limit')

    def test_offset_table_refinement_never_reselects_widths(self):
        self.backend.curved = True
        self.config.device.grid_convergence_rtol = 1e-5
        self.config.optimizer.max_grid_refinements = 1
        self.config.optimizer.sweep_width_samples = 5
        result = self.run_fit()
        self.assertEqual(len(result.optimizer_history), 2)
        self.assertGreater(result.optimizer_history[1]['offset_sweep_samples'], result.optimizer_history[0]['offset_sweep_samples'])
        ids = {h['frozen_width_id'] for h in result.optimizer_history}
        self.assertEqual(ids, {result.sweep_report['stages']['width']['freeze_id']})

    def test_invalid_width_slope_is_rejected_before_spending_coupling_work(self):
        for field in ('maximum_slope_m_per_m','maximum_curvature_per_m'):
            with self.subTest(field=field):
                setattr(self.config.optimizer,field,1e-6)
                with self.assertRaisesRegex(ValueError,'Frozen width curve|No valid monotone'):
                    self.run_fit()
                self.assertEqual(self.backend.calls, [])
                setattr(self.config.optimizer,field,None)

    def test_dense_report_exposes_between_anchor_target_error(self):
        def spiked(*args, **kwargs):
            grid = evaluate_design_profiles(*args, **kwargs)
            if len(args[6]) > 17:
                c = grid[0][1]
                coupling = c.kappa+1000  # Deliberate SYNTHETIC feature missed by the anchor-only objective.
                half = np.sqrt((c.delta_beta/2)**2+coupling**2+0j)
                grid[0][1] = extract_coupling(c.beta_upper, c.beta_lower,
                    (c.beta_upper+c.beta_lower)/2+half, (c.beta_upper+c.beta_lower)/2-half)
            return grid
        with patch('vlac.sequential_anchors.evaluate_design_profiles', side_effect=spiked):
            result = self.run_fit()
        anchor = [row[::2] for row in result.cross_coefficients]
        anchor_value = minimax_objective(anchor, result.anchor_z_m, self.config.device.length_m,
                                        self.endpoint.delta_beta_max_rad_per_m, target_spec=result.target_spec)[0]
        self.assertGreater(result.objective, anchor_value+.3)
        self.assertFalse(result.grid_converged)
        self.assertEqual(result.sweep_report['stages']['validation']['direct_locations'], 33)

    def test_capacity_target_and_full_complex_fit_remain_separate_from_width_stage(self):
        self.config.optimizer.target_policy = FEASIBLE
        self.config.optimizer.capacity_max_refinements = 1
        self.backend = capacity_fixtures.CapacityBackend()
        self.backend.imaginary = 0.5
        result = self.run_fit()
        self.assertTrue(result.target_spec['ratio_shortfall'])
        report = profile_report(result, self.endpoint, self.config)
        self.assertEqual(report['status'], 'review')
        self.assertIn('delta_beta', report['objective_components'])
        self.assertEqual(len(result.sweep_report['capacity_selection']['selection_table']['width_m']),17)
        expected = component_objectives(result.cross_coefficients, result.z_m, self.config, self.endpoint, result.target_spec)
        self.assertEqual(report['objective_components'], expected)
        validate_solution(result, self.endpoint, self.config)

    def test_soft_plan_cannot_substitute_fewer_anchors_or_omit_first_midpoint_check(self):
        self.config.optimizer.max_grid_refinements = 2
        self.config.device.z_samples_max = 129
        with patch('vlac.sequential_anchors.ProfilePlanner.allows', return_value=False), \
             patch('vlac.sequential_anchors._axis_validation_errors', return_value=1.):
            result = self.run_fit()
        self.assertEqual(len(result.anchor_z_m), 17)
        self.assertEqual(len(result.z_m), 33)
        self.assertEqual(result.grid_convergence_history[-1]['stop_reason'], 'completion_plan_coefficient_refinement_deferred')

    def test_post_offset_detuning_change_is_reported_without_refitting_widths(self):
        original=self.backend.evaluate_coefficients
        def shifted(g,wavelength,**kwargs):
            c,ref=original(g,wavelength,**kwargs)
            if abs(g.d_c2c_m)<7e-6:
                delta=c.delta_beta+100.  # Deliberate SYNTHETIC offset-dependent detuning.
                half=np.sqrt((delta/2)**2+c.kappa**2+0j)
                c=extract_coupling(c.beta_lower+delta,c.beta_lower,
                    c.beta_lower+delta/2+half,c.beta_lower+delta/2-half)
            return c,ref
        self.config.device.grid_convergence_rtol=.01
        with patch.object(self.backend,'evaluate_coefficients',side_effect=shifted):
            result=self.run_fit()
        stages=result.sweep_report['stages']
        self.assertAlmostEqual(stages['coupling']['post_offset_detuning_change_normalized'],.05)
        self.assertFalse(stages['coupling']['detuning_recheck_passed'])
        self.assertFalse(result.grid_converged)
        np.testing.assert_array_equal(stages['width']['selected_width_m'],result.w1_control_m)

    def test_handoff_roundtrip_rejects_changed_frozen_width_evidence_and_missing_midpoints(self):
        self.config.optimizer.target_policy = FEASIBLE
        self.config.optimizer.capacity_max_refinements = 1
        self.backend = capacity_fixtures.CapacityBackend()
        result = self.run_fit()
        altered=copy.deepcopy(result)
        altered.sweep_report['stages']['width']['objective']+=1.
        with self.assertRaisesRegex(ValueError,'Width-stage metrics'):
            validate_solution(altered,self.endpoint,self.config)
        with tempfile.TemporaryDirectory() as folder:
            artifact = write_artifact(folder, 2, self.config, self.endpoint, solution=result)
            self.assertEqual(artifact['schema_version'],5)
            _, loaded, _, _ = load_block(folder,2,self.config)
            self.assertEqual(loaded.sweep_report['stages'], result.sweep_report['stages'])
            artifact['payload']['solution']['sweep_report']['stages']['coupling']['frozen_width_id']='changed'
            artifact['content_id']=digest({'physics':artifact['physics_signature'],'payload':artifact['payload']})
            artifact.pop('sha256');artifact['sha256']=digest(artifact)
            Path(folder,'block2_result.json').write_text(json.dumps(artifact))
            with self.assertRaisesRegex(ValueError,'frozen geometry'):
                load_block(folder,2,self.config)
        sparse = replace(result,z_m=result.anchor_z_m, cross_coefficients=[row[::2] for row in result.cross_coefficients],
                         delta_target_rad_per_m=result.delta_target_rad_per_m[::2], kappa_target_rad_per_m=result.kappa_target_rad_per_m[::2])
        sparse.objective=minimax_objective(sparse.cross_coefficients,sparse.z_m,self.config.device.length_m,
                                          self.endpoint.delta_beta_max_rad_per_m,target_spec=sparse.target_spec)[0]
        with self.assertRaisesRegex(ValueError,'33 anchor/midpoint'):
            validate_solution(sparse,self.endpoint,self.config)

    def test_block1_physics_identity_is_unchanged_and_bar_preserves_17_geometry_knots(self):
        old=copy.deepcopy(self.config);old.optimizer.method='sweep_anchored_v1';old.device.z_samples_initial=5
        self.assertEqual(physics_signature(old,1),physics_signature(self.config,1))
        self.assertNotEqual(physics_signature(old,2),physics_signature(self.config,2))
        self.config.characterization.enabled=False
        result=self.run_fit()
        with tempfile.TemporaryDirectory() as folder:
            run_bar(self.backend,self.config,self.bank,self.endpoint,result,folder)
            _,loaded,_,_=load_block(folder,3,self.config)
        np.testing.assert_array_equal(loaded.anchor_z_m,result.anchor_z_m)
        self.assertEqual(len(loaded.z_m),33)

    def test_cli_budget_stop_is_incomplete_and_never_publishes_a_coarse_handoff(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=root/'config.json'
            raw=self.config.as_dict();raw['project_root']=str(ROOT);c.write_text(json.dumps(raw))
            write_artifact(root/'endpoint',1,self.config,self.endpoint)
            with patch('vlac.cli._backend',return_value=contextlib.nullcontext(self.backend)), \
                 patch.object(self.backend,'evaluate_coefficients',side_effect=BudgetExceeded('SYNTHETIC hard budget')), \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code=cli.main(['block2','--config',str(c),'--endpoint-dir',str(root/'endpoint'),'--out',str(root/'trial')])
            self.assertEqual(code,3)
            self.assertFalse((root/'trial/block2_result.json').exists())
            self.assertEqual(json.loads((root/'trial/last_attempt.json').read_text())['status'],'incomplete')

    def test_cli_exports_direct_midpoints_and_stages_for_new_method(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);c=root/'config.json'
            raw=self.config.as_dict();raw['project_root']=str(ROOT);c.write_text(json.dumps(raw))
            write_artifact(root/'endpoint',1,self.config,self.endpoint)
            with patch('vlac.cli._backend',return_value=contextlib.nullcontext(self.backend)), \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code=cli.main(['block2','--config',str(c),'--endpoint-dir',str(root/'endpoint'),
                    '--out',str(root/'trial'),'--sweep-width-samples','5','--max-refinements','0'])
            self.assertEqual(code,0)
            report=json.loads((root/'trial/block2_summary.json').read_text())
            self.assertEqual(report['geometry_anchor_count'],17)
            self.assertEqual(report['direct_coefficient_z_locations'],33)
            self.assertFalse(report['combined_objective_used_for_selection'])
            _,loaded,_,_=load_block(root/'trial',2,self.config)
            self.assertEqual(len(loaded.anchor_z_m),17)


if __name__ == '__main__':
    unittest.main()
