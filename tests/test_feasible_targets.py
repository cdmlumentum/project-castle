"""Capacity targets and handoffs: all optical fixtures are explicitly SYNTHETIC."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch
import numpy as np

from vlac import cli
from vlac.config import load_config, config_from_dict
from vlac.targets import FIXED, FEASIBLE, specification, resolve
from vlac.profiles import target_profiles, minimax_objective
from vlac.optimize import optimize_profiles, _axis_validation_errors
from vlac.coupling_capacity import capacity_path
from vlac.modes import extract_coupling
from vlac.block_io import write_artifact, load_block, validate_solution, physics_signature, digest
from vlac.blocks import profile_report, run_bar, run_propagation
from vlac.profile_diagnostics import export_profile_diagnostics
import test_sweep_anchored as sweep_fixtures

ROOT = sweep_fixtures.ROOT


class CapacityBackend(sweep_fixtures.SweepBackend):
    """SYNTHETIC tent coupling with independently configurable peaks/dispersion."""
    def __init__(self):
        super().__init__()
        self.factor=.2
        self.peak=0.
        self.dispersion=1.

    def evaluate_coefficients(self,g,wavelength,**kwargs):
        _, reference = super().evaluate_coefficients(g,wavelength,**kwargs)
        delta=(g.w1_m-1.3e-6)/.5e-6*2000 if g.state=='cross' else 4000.
        x=g.d_c2c_m
        shape=((x+8e-6)/(self.peak+8e-6) if x<=self.peak else (8e-6-x)/(8e-6-self.peak))
        if self.curved: shape=shape**2
        coupling=self.factor*(1000+200*(g.w1_m-1.3e-6)/.5e-6)*shape
        if wavelength>1.3e-6: coupling*=self.dispersion
        coupling+=1j*self.imaginary*shape
        half=np.sqrt((delta/2)**2+coupling**2+0j)
        return extract_coupling(1e7+delta,1e7,1e7+delta/2+half,1e7+delta/2-half),reference


class FeasibleTargetTests(unittest.TestCase):
    def setUp(self):
        fixture=sweep_fixtures.SweepTests();fixture.setUp()
        self.config,self.endpoint,self.bank=fixture.config,fixture.endpoint,fixture.bank
        self.config.optimizer.target_policy=FEASIBLE
        self.config.optimizer.capacity_max_refinements=1
        self.backend=CapacityBackend()

    def run_sweep(self,**kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            return optimize_profiles(self.backend,self.config,self.bank,self.endpoint,**kwargs)

    def table(self, middle):
        z=np.array([0.,self.config.device.length_m/2,self.config.device.length_m])
        offsets=np.linspace(-8e-6,8e-6,5)
        rows=np.zeros((3,2,5),complex)
        rows[1]=middle
        return rows,offsets,z

    def test_standard_defaults_and_legacy_config_semantics(self):
        for name in ('default.json','native.json','native_sweep.json'):
            self.assertEqual(load_config(ROOT/'config'/name).optimizer.target_policy,FEASIBLE)
        self.assertEqual(load_config(ROOT/'config/native_sweep_fixed_ratio.json').optimizer.target_policy,FIXED)
        raw=self.config.as_dict()
        for key in ('target_policy','requested_kappa_over_delta','capacity_max_refinements'):
            raw['optimizer'].pop(key)
        self.assertEqual(config_from_dict(raw).optimizer.target_policy,FIXED)
        legacy=copy.deepcopy(self.config);legacy.optimizer.target_policy=FIXED
        self.assertEqual(physics_signature(legacy,1),physics_signature(self.config,1))
        self.assertNotEqual(physics_signature(legacy,2),physics_signature(self.config,2))

    def test_shortfall_scales_only_coupling_and_emits_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',UserWarning)
            result=optimize_profiles(self.backend,self.config,self.bank,self.endpoint)
        self.assertTrue(any('capacity shortfall' in str(w.message) for w in caught))
        spec=result.target_spec
        self.assertAlmostEqual(spec['kappa_max_rad_per_m'],200.,places=5)
        np.testing.assert_array_equal(result.delta_target_rad_per_m,target_profiles(result.z_m,self.config.device.length_m,2000.)[0])
        self.assertAlmostEqual(result.kappa_target_rad_per_m.max(),200.,places=5)
        self.assertAlmostEqual(result.objective,minimax_objective(result.cross_coefficients,result.z_m,
            self.config.device.length_m,2000.,target_spec=spec)[0])
        report=profile_report(result,self.endpoint,self.config)
        self.assertEqual(report['status'],'review')
        self.assertFalse(report['original_requested_ratio_met'])
        self.assertTrue(report['warnings'])
        validate_solution(result,self.endpoint,self.config)
        # First coupled work is at the phase-matched midpoint width, not an endpoint.
        self.assertAlmostEqual(self.backend.calls[0][0].w1_m,1.3e-6)

    def test_capacity_above_request_does_not_increase_target(self):
        self.backend.factor=2.
        result=self.run_sweep()
        self.assertGreater(result.target_spec['capacity_rad_per_m'],1000.)
        self.assertEqual(result.target_spec['kappa_max_rad_per_m'],1000.)
        self.assertFalse(result.target_spec['ratio_shortfall'])

    def test_offset_peak_is_directly_refined_instead_of_assumed_zero(self):
        self.backend.peak=2e-6
        self.config.device.grid_convergence_rtol=.01
        self.config.optimizer.capacity_max_refinements=2
        result=self.run_sweep()
        report=result.sweep_report['capacity_selection']
        self.assertAlmostEqual(report['midpoint_peak_offset_m'],2e-6)
        self.assertAlmostEqual(report['midpoint_common_peak_rad_per_m'],200.,places=5)
        self.assertTrue(report['converged'])
        self.assertGreater(len(report['selection_table']['offset_m']),5)

    def test_wavelengths_must_share_one_offset(self):
        rows,offsets,z=self.table([[0,100,80,10,0],[0,10,80,100,0]])
        result=capacity_path(rows,offsets,z,self.config)
        self.assertAlmostEqual(result['capacity_rad_per_m'],80.)
        self.assertEqual(result['capacity_witness_offset_m'][1],0.)

    def test_nonmidpoint_capacity_can_limit_amplitude(self):
        z=np.linspace(0,self.config.device.length_m,5)
        offsets=np.linspace(-8e-6,8e-6,5)
        rows=np.zeros((5,2,5),complex)
        rows[1:4,:,1:4]=100.
        rows[1,:,1:4]=.1
        result=capacity_path(rows,offsets,z,self.config)
        self.assertLess(result['capacity_rad_per_m'],100.)
        self.assertEqual(result['limiting_anchor'],1)

    def test_capacity_path_obeys_monotone_offset_ordering(self):
        z=np.linspace(0,self.config.device.length_m,5)
        offsets=np.linspace(-8e-6,8e-6,5)
        rows=np.ones((5,2,5),complex)
        rows[1,:,3]=100.;rows[2,:,1]=100.;rows[3,:,3]=100.
        result=capacity_path(rows,offsets,z,self.config)
        path=np.array(result['capacity_witness_offset_m'])
        self.assertTrue(np.all(np.diff(path)>=0))
        self.assertLess(result['capacity_rad_per_m'],100.)

    def test_invalid_and_imaginary_coupling_cannot_inflate_capacity(self):
        rows,offsets,z=self.table([[0,20,np.nan,10,0],[0,20,np.nan,10,0]])
        self.assertAlmostEqual(capacity_path(rows,offsets,z,self.config)['capacity_rad_per_m'],20.)
        rows[1]=1+1000j
        with self.assertRaisesRegex(ValueError,'No positive'):
            capacity_path(rows,offsets,z,self.config)
        rows[1]=np.nan
        with self.assertRaises(ValueError):capacity_path(rows,offsets,z,self.config)

    def test_no_per_wavelength_target_or_hidden_dispersion_fix(self):
        self.backend.dispersion=1.5
        result=self.run_sweep()
        self.assertEqual(result.kappa_target_rad_per_m.ndim,1)
        self.assertGreater(result.optimizer_history[-1]['offset_target_error'],.1)
        self.assertNotEqual(result.sweep_report['capacity_selection']['midpoint_kappa_real_at_common_peak_rad_per_m'][0],
                            result.sweep_report['capacity_selection']['midpoint_kappa_real_at_common_peak_rad_per_m'][1])

    def test_zero_capacity_and_inconsistent_specifications_fail(self):
        for capacity in (0.,-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):specification(2000.,policy=FEASIBLE,capacity=capacity)
        spec=specification(2000.,policy=FEASIBLE,capacity=200.)
        spec['kappa_max_rad_per_m']=100.
        with self.assertRaisesRegex(ValueError,'inconsistent'):resolve(2000.,spec)

    def test_configuration_rejects_unsupported_methods_and_bad_budgets(self):
        for field,value in [('requested_kappa_over_delta',0.),('requested_kappa_over_delta',float('nan')),
                            ('capacity_max_refinements',-1),('capacity_max_refinements',True)]:
            cfg=copy.deepcopy(self.config);setattr(cfg.optimizer,field,value)
            with self.assertRaises(ValueError):cfg.validate()
        self.config.optimizer.method='bounded_powell'
        with self.assertRaisesRegex(ValueError,'requires sweep'):self.config.validate()

    def test_even_initial_z_grid_gets_explicit_midpoint(self):
        self.config.device.z_samples_initial=4
        result=self.run_sweep()
        self.assertIn(self.config.device.length_m/2,result.anchor_z_m)
        self.config.device.z_samples_max=5
        with self.assertRaisesRegex(ValueError,'explicit midpoint'):self.config.validate()

    def test_optical_execution_errors_propagate_without_rescaling_fallback(self):
        with patch.object(self.backend,'evaluate_coefficients',side_effect=RuntimeError('SYNTHETIC solver failure')):
            with self.assertRaisesRegex(RuntimeError,'solver failure'):self.run_sweep()

    def test_unverified_peak_is_review_and_explicitly_reported(self):
        self.config.optimizer.capacity_max_refinements=0
        result=self.run_sweep()
        self.assertFalse(result.sweep_report['capacity_selection']['converged'])
        self.assertFalse(profile_report(result,self.endpoint,self.config)['capacity_checks_passed'])

    def test_target_is_frozen_across_grid_refinement_and_resume(self):
        self.backend.curved=True
        self.config.device.grid_convergence_rtol=1e-5
        self.config.optimizer.max_grid_refinements=1
        self.config.optimizer.sweep_samples_max=33
        with tempfile.TemporaryDirectory() as folder:
            result=self.run_sweep(checkpoint_dir=folder)
            self.assertGreater(len(result.optimizer_history),1)
            self.assertEqual(len({r['kappa_normalization_rad_per_m'] for r in result.optimizer_history}),1)
            with patch('vlac.coupling_capacity.measure',side_effect=AssertionError('Target remeasured on resume')):
                resumed=self.run_sweep(checkpoint_dir=folder)
            self.assertEqual(result.target_spec,resumed.target_spec)

    def test_interrupt_reuses_complete_rows_and_keeps_original_target(self):
        original=self.backend.evaluate_coefficients
        count=0
        def interrupted(*args,**kwargs):
            nonlocal count
            count+=1
            if count==13:raise RuntimeError('SYNTHETIC interruption')
            return original(*args,**kwargs)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(self.backend,'evaluate_coefficients',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'interruption'):self.run_sweep(checkpoint_dir=folder)
            before=len(self.backend.calls)
            resumed=self.run_sweep(checkpoint_dir=folder)
            resumed_calls=len(self.backend.calls)-before
            self.backend=CapacityBackend()
            cold=self.run_sweep()
            self.assertLess(resumed_calls,len(self.backend.calls))
            self.assertEqual(resumed.target_spec,cold.target_spec)
            np.testing.assert_array_equal(resumed.d_c2c_control_m,cold.d_c2c_control_m)

    def test_schema_five_roundtrip_relabeling_and_capacity_evidence(self):
        result=self.run_sweep()
        with tempfile.TemporaryDirectory() as folder:
            artifact=write_artifact(folder,2,self.config,self.endpoint,solution=result)
            self.assertEqual(artifact['schema_version'],5)
            _,loaded,_,_=load_block(folder,2,self.config)
            self.assertEqual(loaded.target_spec,result.target_spec)
            artifact['schema_version']=4
            artifact.pop('sha256');artifact['sha256']=digest(artifact)
            Path(folder,'block2_result.json').write_text(json.dumps(artifact))
            with self.assertRaisesRegex(ValueError,'schema 5'):load_block(folder,2,self.config)
        broken=copy.deepcopy(result)
        broken.sweep_report['capacity_selection']['capacity_rad_per_m']*=2
        with self.assertRaisesRegex(ValueError,'capacity'):validate_solution(broken,self.endpoint,self.config)
        broken=copy.deepcopy(result);broken.target_spec=None
        with self.assertRaisesRegex(ValueError,'target policy'):validate_solution(broken,self.endpoint,self.config)

    def test_existing_block_one_is_reusable_but_old_block_two_is_not_relabeled(self):
        legacy=copy.deepcopy(self.config);legacy.optimizer.target_policy=FIXED
        with tempfile.TemporaryDirectory() as folder:
            write_artifact(folder,1,legacy,self.endpoint)
            endpoint,_,_,_=load_block(folder,1,self.config)
            self.assertEqual(endpoint.delta_beta_max_rad_per_m,2000.)
            result=optimize_profiles(self.backend,legacy,self.bank,self.endpoint)
            write_artifact(folder,2,legacy,self.endpoint,solution=result)
            with self.assertRaisesRegex(ValueError,'incompatible'):load_block(folder,2,self.config)

    def test_exports_report_both_adjusted_and_original_objectives(self):
        result=self.run_sweep()
        with tempfile.TemporaryDirectory() as folder:
            export_profile_diagnostics(folder,self.config,self.endpoint,result)
            data=json.loads(Path(folder,'block2_target_comparison.json').read_text())
            self.assertEqual(data['K_rad_per_m'],result.target_spec['kappa_max_rad_per_m'])
            self.assertAlmostEqual(data['objective_achieved'],result.objective)
            self.assertGreater(data['objective_against_original_requested_target'],data['objective_achieved'])
            self.assertFalse(data['original_requested_ratio_met'])
            self.assertTrue(Path(folder,'block2_target_comparison.pdf').read_bytes().startswith(b'%PDF'))

    def test_downstream_blocks_preserve_targets_and_target_metadata(self):
        result=self.run_sweep()
        self.config.characterization.enabled=False
        with tempfile.TemporaryDirectory() as folder:
            bar,artifact=run_bar(self.backend,self.config,self.bank,self.endpoint,result,folder)
            self.assertEqual(artifact['schema_version'],5)
            _,loaded,_,_=load_block(folder,3,self.config)
            self.assertEqual(loaded.target_spec,result.target_spec)
            run_propagation(self.config,self.bank,self.endpoint,result,bar,folder)
            metadata=json.loads(Path(folder,'metadata.json').read_text())
            self.assertEqual(metadata['selected_global_geometry']['kappa_max_rad_per_m'],result.target_spec['kappa_max_rad_per_m'])

    def test_grid_validation_normalizes_coupling_by_saved_amplitude(self):
        result=self.run_sweep()
        checked=copy.deepcopy(result.cross_coefficients)
        checked[0][1].kappa+=1.
        error=_axis_validation_errors(result.cross_coefficients,checked,result.z_m,result.z_m,1,2000.,
            kappa_scale=result.target_spec['kappa_max_rad_per_m'])
        self.assertAlmostEqual(error,1/result.target_spec['kappa_max_rad_per_m'])

    def test_characterization_retains_targets_and_rejects_other_normalization(self):
        from dataclasses import replace
        from vlac.characterize import validate_characterization
        result=self.run_sweep()
        self.config.characterization.enabled=True
        self.config.characterization.max_refinements=0
        with tempfile.TemporaryDirectory() as folder:
            self.config.output.cache_sqlite=str(Path(folder)/'cache.sqlite')
            bar,artifact=run_bar(self.backend,self.config,self.bank,self.endpoint,result,folder)
            data=artifact['payload']['characterization']
            self.assertEqual(data['target_spec'],result.target_spec)
            validate_characterization(data,self.config,self.endpoint,result)
            other=copy.deepcopy(result)
            other.target_spec=specification(2000.,policy=FEASIBLE,capacity=100.)
            with self.assertRaisesRegex(ValueError,'target normalization'):
                validate_characterization(data,self.config,self.endpoint,other)
            run_propagation(self.config,self.bank,self.endpoint,result,bar,folder,characterization=data)
            import csv
            with Path(folder,'characterization_coefficients.csv').open(newline='') as stream:
                rows=list(csv.DictReader(stream))
            cross=[r for r in rows if r['state']=='cross']
            self.assertAlmostEqual(max(float(r['kappa_target_rad_per_m']) for r in cross),200.,places=5)

    def test_cli_target_overrides_and_explicit_trial_budgets(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'config.json'
            raw=self.config.as_dict();raw['project_root']=str(ROOT)
            path.write_text(json.dumps(raw));write_artifact(root/'endpoint',1,self.config,self.endpoint)
            with patch('vlac.cli._backend',return_value=contextlib.nullcontext(self.backend)),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code=cli.main(['block2','--config',str(path),'--endpoint-dir',str(root/'endpoint'),
                    '--out',str(root/'out'),'--target-policy',FEASIBLE,'--requested-kappa-over-delta','.4',
                    '--capacity-max-refinements','1','--max-refinements','0','--max-solves','300','--max-seconds','120'])
            self.assertEqual(code,0)
            summary=json.loads((root/'out/block2_summary.json').read_text())
            self.assertEqual(summary['target_spec']['requested_kappa_over_delta'],.4)
            self.assertEqual(summary['status'],'review')


if __name__=='__main__':unittest.main()
