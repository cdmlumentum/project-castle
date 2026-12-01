"""Single-wavelength contracts; all optical fixtures below are SYNTHETIC."""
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
from scipy.io import loadmat

from vlac import cli
from vlac.adaptive_endpoint import WidthEvaluator, _surrogate_pairs, search_endpoints_adaptive
from vlac.block0 import test_cases, input_identity
from vlac.block_io import load_block, write_artifact, physics_signature, digest, validate_endpoint
from vlac.blocks import run_bar, run_propagation
from vlac.characterize import characterize_profile, interpolation_error, validate_characterization
from vlac.config import load_config, config_from_dict, WorkflowConfig
from vlac.coupling_capacity import capacity_path
from vlac.materials import build_material_bank
from vlac.modes import ModeSnapshot
from vlac.native_backend import NativeLumapiBackend
from vlac.native_mode import prepare_bundle
from vlac.optimize import optimize_profiles
from vlac.python_pso import EndpointEvaluator
from vlac.python_pso import generation_detuning_fields
from vlac.sequential_anchors import initial_workload
from vlac.spectral import SINGLE, BAND, design_wavelengths, interpolate_wavelengths
from vlac.targets import FEASIBLE
import test_sweep_anchored as sweep
import test_feasible_targets as capacity
import test_python_pso as endpoint_fixtures

ROOT = Path(__file__).resolve().parents[1]


class BarNegativeEndpointBackend(endpoint_fixtures.SyntheticBackend):
    """SYNTHETIC: cross detuning crosses zero; bar stays negative at all widths."""
    bar_shift = -.12
    def solve_isolated_mode(self, geometry, wavelength, *, guide, reference=None,
                            compact_x=None, use_cache=True, **kwargs):
        self.calls.append((guide, geometry, wavelength, use_cache, reference))
        shift = 0. if guide == 'lower' else (
            .1*(geometry.w1_m/1e-6-1.4) if geometry.state == 'cross' else self.bar_shift)
        return ModeSnapshot(complex(1.8+shift), np.ones((4,4))/4,
                            np.zeros((4,4)), 1., .8, 'synthetic bar-negative'), 1.


class SingleWavelengthTests(unittest.TestCase):
    def setUp(self):
        fixture = sweep.SweepTests(); fixture.setUp()
        self.config, self.endpoint = fixture.config, copy.deepcopy(fixture.endpoint)
        self.config.device = replace(self.config.device,wavelength_policy=SINGLE,target_wavelength_m=1.31e-6,
            z_samples_initial=17,z_samples_max=65,wavelength_samples_initial=1,wavelength_samples_max=1)
        self.config.optimizer.method = 'sequential_17_anchor_v1'
        self.config.optimizer.target_policy = FEASIBLE
        self.config.optimizer.capacity_max_refinements = 1
        self.endpoint.wavelengths_m = np.array([1.31e-6])
        self.endpoint.endpoint_records = [dict(r,wavelength_m=1.31e-6) for r in self.endpoint.endpoint_records
                                          if r['wavelength_m']==1.26e-6]
        self.backend = capacity.CapacityBackend()
        self.bank = build_material_bank(self.config)

    def fit(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            return optimize_profiles(self.backend,self.config,self.bank,self.endpoint)

    def test_defaults_1310_and_historical_config_migration(self):
        np.testing.assert_array_equal(design_wavelengths(WorkflowConfig()),[1.31e-6])
        self.assertEqual(config_from_dict({}).device.wavelength_policy,BAND)
        for name in ('default.json','native.json','native_sequential_17.json'):
            c=load_config(ROOT/'config'/name)
            np.testing.assert_array_equal(design_wavelengths(c),[1.31e-6])
        raw=load_config(ROOT/'config/native_sweep.json').as_dict()
        signature=physics_signature(config_from_dict(raw),2)
        raw['device'].pop('wavelength_policy'); raw['device'].pop('target_wavelength_m')
        migrated=config_from_dict(raw)
        self.assertEqual(migrated.device.wavelength_policy,BAND)
        self.assertEqual(physics_signature(migrated,2),signature)
        np.testing.assert_array_equal(design_wavelengths(migrated),[1.26e-6,1.34e-6])

    def test_invalid_targets_assessment_axes_and_material_support(self):
        for target in (0.,-1.,float('nan'),float('inf'),True,1.55e-6):
            with self.subTest(target=target), self.assertRaises(ValueError):
                replace(self.config,device=replace(self.config.device,target_wavelength_m=target)).validate()
        for waves in ([],[1.32e-6,1.30e-6],[1.31e-6,1.31e-6],[float('nan')]):
            with self.subTest(waves=waves), self.assertRaises(ValueError):
                replace(self.config,characterization=replace(self.config.characterization,wavelengths_m=waves)).validate()

    def test_cli_target_and_workload_use_one_wavelength(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(['plan','--wavelength-nm','1320']),0)
        plan=json.loads(output.getvalue())
        np.testing.assert_allclose(plan['design_wavelengths_m'],[1.32e-6],rtol=0,atol=1e-20)
        work=initial_workload(load_config(ROOT/'config/native.json'))
        self.assertEqual(work['initial_coupling_table_slots'],73)
        self.assertEqual(work['coupling_sampling'],'adaptive_permitted_offsets_v1')
        self.assertEqual(work['check_grid_coefficient_slots'],33)
        standard=load_config(ROOT/'config/native.json')
        same=cli._execution_overrides(standard,{'wavelength_nm':1310})
        self.assertEqual(physics_signature(standard,1),physics_signature(same,1))

    def test_endpoint_objective_checks_both_states_at_one_wavelength(self):
        backend=endpoint_fixtures.SyntheticBackend(self.config)
        evaluator=EndpointEvaluator(backend,self.config,self.bank)
        evaluator.precompute_lower()
        score,rows=evaluator.evaluate([.6e-6,1.7e-6])
        self.assertEqual(len(rows),4)
        self.assertEqual(len(backend.calls),6)
        self.assertEqual({r['wavelength_m'] for r in rows},{1.31e-6})
        self.assertEqual(score,min(abs(r['delta_beta_real_rad_per_m']) for r in rows))
        fields=generation_detuning_fields(rows)
        self.assertIn('delta_beta_cross_in_lambda_target_rad_per_m',fields)
        self.assertNotIn('delta_beta_cross_in_lambda_max_rad_per_m',fields)

    def test_adaptive_proposals_apply_signs_and_balance_only_to_cross_state(self):
        config = load_config(ROOT/'config/native.json')
        backend = BarNegativeEndpointBackend(config)
        backend.bar_shift = -.025  # Keep bar in the score even though its sign is unrestricted.
        evaluator = WidthEvaluator(backend, config, build_material_bank(config))
        evaluator.precompute_lower()
        samples = {w: evaluator.evaluate_width(w) for w in (.9e-6,1.1e-6,1.7e-6,2e-6)}
        self.assertTrue(all(s['records'][1]['delta_beta_real_rad_per_m'] < 0
                            for s in samples.values()))
        proposals = _surrogate_pairs(samples,evaluator,config)
        self.assertTrue(proposals, 'Negative bar detuning must not reject cross-feasible proposals.')
        wi,wo,score,mismatch = proposals[0]
        self.assertLess(wi,1.4e-6)
        self.assertGreater(wo,1.4e-6)
        self.assertLessEqual(mismatch,config.endpoint_search.cross_magnitude_balance_rtol)
        self.assertAlmostEqual(score,2*np.pi*.025/1.31e-6,places=6)

    def test_adaptive_single_wavelength_refines_and_freshly_verifies_bar_negative_pair(self):
        config = load_config(ROOT/'config/native.json')
        backend = BarNegativeEndpointBackend(config)
        with tempfile.TemporaryDirectory() as folder:
            result = search_endpoints_adaptive(backend,config,build_material_bank(config),output_dir=folder)
            history = json.loads((Path(folder)/'endpoint_adaptive_history.json').read_text())['refinements']
            verification = json.loads((Path(folder)/'endpoint_adaptive_verification.json').read_text())
        self.assertTrue(any(h['predicted_pair'] is not None for h in history))
        self.assertAlmostEqual(result.delta_beta_max_rad_per_m,2*np.pi*.06/1.31e-6,places=6)
        self.assertEqual(len(result.endpoint_records),4)
        self.assertTrue(all(r['delta_beta_real_rad_per_m'] < 0 for r in result.endpoint_records if r['state']=='bar'))
        self.assertEqual(verification['status'],'passed')
        self.assertEqual(verification['fresh_mode_solves'],6)
        self.assertEqual(len([c for c in backend.calls if not c[3]]),6)

    def test_17_widths_frozen_then_offsets_with_33_direct_single_wavelength_samples(self):
        result=self.fit()
        self.assertEqual(len(result.w1_control_m),17)
        self.assertEqual(result.sweep_report['stages']['width']['status'],'frozen')
        self.assertEqual(len(result.cross_coefficients),1)
        self.assertEqual(len(result.cross_coefficients[0]),33)
        self.assertEqual({w for _,w,_ in self.backend.calls},{1.31e-6})
        self.assertEqual(result.grid_convergence_history[0]['wavelength_check'],'not_applicable_single_wavelength')
        self.assertEqual(result.sweep_report['stages']['width']['freeze_id'],
                         result.sweep_report['stages']['coupling']['frozen_width_id'])
        self.assertEqual(result.target_spec['requested_kappa_max_rad_per_m'],1000.)
        self.assertTrue(result.target_spec['ratio_shortfall'])

    def test_all_four_handoffs_and_two_state_two_launch_propagation(self):
        result=self.fit()
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)
            for block in (1,2):
                artifact=write_artifact(base/f'b{block}',block,self.config,self.endpoint,
                    **({'solution':result} if block==2 else {}))
                self.assertEqual(artifact['schema_version'],6)
                self.assertEqual(len(load_block(base/f'b{block}',block,self.config)[0].endpoint_records),4)
            bar,artifact=run_bar(self.backend,self.config,self.bank,self.endpoint,result,base/'b3')
            self.assertEqual(artifact['schema_version'],6)
            self.assertEqual(len(bar),1)
            run_propagation(self.config,self.bank,self.endpoint,result,bar,base/'b4')
            final=load_block(base/'b4',4,self.config)[3]
            self.assertEqual(len(final['payload']['performance']),4)
            self.assertEqual({r['wavelength_nm'] for r in final['payload']['performance']},{1310.})

    def test_handoff_rejects_other_target_old_schema_and_extra_endpoint_wavelength(self):
        validate_endpoint(self.endpoint,self.config)
        wrong=copy.deepcopy(self.endpoint)
        wrong.endpoint_records.append(dict(wrong.endpoint_records[0],wavelength_m=1.26e-6))
        with self.assertRaises(ValueError):validate_endpoint(wrong,self.config)
        with tempfile.TemporaryDirectory() as folder:
            artifact=write_artifact(folder,1,self.config,self.endpoint)
            changed=replace(self.config,device=replace(self.config.device,target_wavelength_m=1.32e-6))
            with self.assertRaisesRegex(ValueError,'incompatible'):load_block(folder,1,changed)
            artifact['schema_version']=4
            artifact.pop('sha256');artifact['sha256']=digest(artifact)
            Path(folder,'block1_result.json').write_text(json.dumps(artifact))
            with self.assertRaisesRegex(ValueError,'schema 6'):load_block(folder,1,self.config)

    def test_singleton_interpolation_never_predicts_a_different_wavelength(self):
        values=np.ones((1,5))
        np.testing.assert_array_equal(interpolate_wavelengths([1.31e-6],values,[1.31e-6]),values)
        with self.assertRaises(ValueError):interpolate_wavelengths([1.31e-6],values,[1.30e-6])
        result=self.fit()
        self.assertEqual(interpolation_error(result.cross_coefficients,result.cross_coefficients,
            result.z_m,result.wavelengths_m,result.z_m,result.wavelengths_m,2000.,.0015),0.)

    def test_characterization_refines_z_without_adding_wavelengths(self):
        result=self.fit()
        with tempfile.TemporaryDirectory() as folder:
            self.config.output.cache_sqlite=str(Path(folder)/'cache.sqlite')
            value=characterize_profile(self.backend,self.config,self.bank,self.endpoint,result)
            self.assertEqual(value['method'],'direct_nested_z_single_wavelength_v1')
            self.assertEqual(value['wavelengths_m'],[1.31e-6])
            self.assertGreater(len(value['z_m']),len(result.z_m))
            self.assertIn('not applicable',value['validation']['wavelength_validation'])

    def test_explicit_assessment_verifies_new_endpoints_without_changing_design(self):
        result=self.fit()
        frozen=result.w1_control_m.copy(),result.d_c2c_control_m.copy(),copy.deepcopy(result.target_spec)
        def isolated(g,w,*,guide,reference=None,compact_x=False):
            delta=(g.w1_m-1.3e-6)/.5e-6*2000 if g.state=='cross' else 4000.
            beta=1e7+(delta if guide=='upper' else 0.)
            return ModeSnapshot(beta*w/(2*np.pi),np.ones((2,2)),np.zeros((2,2)),1.,.9,'SYNTHETIC assessment',x_m=np.array([-1e-6,1e-6]),y_m=np.array([-1e-6,1e-6])),1.
        self.config.characterization.wavelengths_m=[1.30e-6,1.32e-6]
        with tempfile.TemporaryDirectory() as folder,patch.object(self.backend,'solve_isolated_mode',side_effect=isolated):
            self.config.output.cache_sqlite=str(Path(folder)/'cache.sqlite')
            value=characterize_profile(self.backend,self.config,self.bank,self.endpoint,result,endpoint_wavelengths_only=True)
            self.assertEqual(value['method'],'direct_nested_assessment_v1')
            self.assertGreater(len(value['wavelengths_m']),1)
            self.assertTrue(validate_characterization(value,self.config,self.endpoint,result))
            default_request=replace(self.config,characterization=replace(self.config.characterization,wavelengths_m=None))
            self.assertTrue(validate_characterization(value,default_request,self.endpoint,result))
            self.assertGreater(len(value['assessment_endpoint_records']),4)
        np.testing.assert_array_equal(result.w1_control_m,frozen[0])
        np.testing.assert_array_equal(result.d_c2c_control_m,frozen[1])
        self.assertEqual(result.target_spec,frozen[2])
        self.assertEqual(len(self.endpoint.endpoint_records),4)
        np.testing.assert_array_equal(design_wavelengths(self.config),[1.31e-6])

    def test_block0_and_native_bundle_keep_material_support_separate(self):
        for trial in (False,True):
            cases=test_cases(self.config,trial=trial)
            self.assertEqual({r['wavelength_m'] for rows in cases.values() for r in rows},{1.31e-6})
        other=replace(self.config,device=replace(self.config.device,target_wavelength_m=1.32e-6))
        self.assertNotEqual(input_identity(self.config),input_identity(other))
        evaluator=EndpointEvaluator(self.backend,self.config,self.bank)
        self.assertEqual(evaluator.fresh_verification_solves,6)  # Separate cross/bar lower modes.
        cfg=replace(self.config,endpoint_search=replace(self.config.endpoint_search,method='python_grid'),solver=replace(self.config.solver,isolated_reference='removed_guide_v23',tracking_method='legacy'),
            optimizer=replace(self.config.optimizer,method='bounded_powell',target_policy='fixed_ratio_blackman_v1'))
        with tempfile.TemporaryDirectory() as folder:
            bundle=prepare_bundle(cfg,folder,width_samples=3)
            data=loadmat(bundle/'native_config.mat',simplify_cells=True)['vlac_cfg']
            self.assertEqual(float(data['endpoint_wavelengths_m']),1.31e-6)
            self.assertGreater(len(data['liquid_wavelengths_m']),1)
            self.assertEqual(data['endpoint_lower_state_independent'],0.)


if __name__=='__main__': unittest.main()
