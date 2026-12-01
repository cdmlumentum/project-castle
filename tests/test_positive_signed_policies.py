"""Numerical-policy regressions. Optical fixtures here are SYNTHETIC only."""
import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from vlac.block_io import physics_signature, validate_solution
from vlac.config import load_config, config_from_dict
from vlac.coupling_capacity import capacity_path, measure
from vlac.geometry import AnchoredProfile, make_geometry, solution_profiles
from vlac.modes import extract_coupling
from vlac.native_backend import NativeLumapiBackend
from vlac.numerical_policies import (coupling_root, offset_mask, validate_offset_profile,
    PRINCIPAL_ROOT, CONTINUED_ROOT, SIGNED_OFFSETS, UNRESTRICTED_OFFSETS)
from vlac.optimize import optimize_profiles
from vlac.provenance import checkpoint_identity
import test_sequential_anchors as fixtures
from test_feasible_targets import CapacityBackend
from test_efficiency import backend_without_mode,fixture_modes,geometry
from vlac.materials import build_material_bank

ROOT=Path(__file__).resolve().parents[1]


class PositiveSignedPolicies(unittest.TestCase):
    def config(self):
        return load_config(ROOT/'config/native.json')

    def test_principal_root_is_independent_of_history_and_preserves_complex_square(self):
        values=[9+0j,0j,-4+0j,-4-0j,2+3j,2-3j,-2+1e-14j,-2-1e-14j]
        forward=[coupling_root(v,-100-20j,PRINCIPAL_ROOT) for v in values]
        reverse=[coupling_root(v,100+20j,PRINCIPAL_ROOT) for v in values[::-1]][::-1]
        np.testing.assert_array_equal(forward,reverse)
        np.testing.assert_allclose(np.square(forward),values,rtol=1e-13,atol=1e-13)
        self.assertTrue(all(v.real>=0 for v in forward))
        self.assertEqual(forward[0],3)
        self.assertEqual(forward[2],2j)
        self.assertLess(forward[-1].imag,0)  # Do not discard imaginary coupling.
        self.assertEqual(coupling_root(9,-3,CONTINUED_ROOT),-3)
        c=extract_coupling(4,2,3.2,2.8,branch_policy=PRINCIPAL_ROOT)
        self.assertEqual(c.extraction_flag,'negative_kappa_squared')
        self.assertNotEqual(c.kappa.imag,0)

    def test_defaults_opt_in_but_omitted_historical_fields_are_legacy(self):
        for name in ('default.json','native.json','native_sequential_17.json'):
            c=load_config(ROOT/'config'/name)
            self.assertEqual(c.solver.coupling_branch_policy,PRINCIPAL_ROOT)
            self.assertEqual(c.optimizer.offset_policy,SIGNED_OFFSETS)
        legacy=config_from_dict({})
        self.assertEqual(legacy.solver.coupling_branch_policy,CONTINUED_ROOT)
        self.assertEqual(legacy.optimizer.offset_policy,UNRESTRICTED_OFFSETS)
        for section,key in [('solver','coupling_branch_policy'),('optimizer','offset_policy')]:
            raw=self.config().as_dict();raw[section][key]='invalid'
            with self.assertRaises(ValueError):config_from_dict(raw)

    def test_policy_identity_changes_only_downstream_handoffs(self):
        a=self.config();b=copy.deepcopy(a)
        b.solver.coupling_branch_policy=CONTINUED_ROOT
        b.optimizer.offset_policy=UNRESTRICTED_OFFSETS
        self.assertEqual(physics_signature(a,1),physics_signature(b,1))
        for block in (2,3,4):self.assertNotEqual(physics_signature(a,block),physics_signature(b,block))
        self.assertNotEqual(checkpoint_identity(a,2),checkpoint_identity(b,2))
        c=self.config();c.geometry.d_c2c_input_m=1e-6
        with self.assertRaisesRegex(ValueError,'negative/positive endpoints'):c.validate()
        c=self.config();c.optimizer.method='bounded_powell'
        with self.assertRaisesRegex(ValueError,'sweep method'):c.validate()

    def test_raw_packets_reuse_across_policies_but_derived_identity_does_not(self):
        cfg=self.config()
        with NativeLumapiBackend(cfg) as a:
            g=make_geometry(cfg.geometry,w1_m=1.4e-6,h_rib_m=175e-9,h_gap_m=1e-6,
                            d_c2c_m=-4e-6,state='cross',liquid_index=1.55)
            request=a._raw_request(g,1.31e-6,True,True)
            before=a._raw_key(request)
            derived=a._cache_identity(g,1.31e-6)
            cfg.solver.coupling_branch_policy=CONTINUED_ROOT
            self.assertEqual(before,a._raw_key(request))
            self.assertNotEqual(derived,a._cache_identity(g,1.31e-6))

    def test_python_adapter_switches_policy_without_repeating_raw_eigensolves(self):
        c=load_config(ROOT/'config/python_joint.json')
        with tempfile.TemporaryDirectory() as folder:
            backend=backend_without_mode(c,build_material_bank(c),folder)
            with patch.object(backend,'_mode_candidates',return_value=fixture_modes()) as solve:
                old,_=backend.evaluate_coefficients(geometry(c),1.31e-6,previous_kappa=-1e9)
                self.assertLess(old.kappa.real,0)
                count=solve.call_count
                c.solver.coupling_branch_policy=PRINCIPAL_ROOT
                new,_=backend.evaluate_coefficients(geometry(c),1.31e-6,previous_kappa=-1e9)
                self.assertGreater(new.kappa.real,0)
                self.assertAlmostEqual(new.kappa,-old.kappa)
                self.assertEqual(solve.call_count,count)

    def test_capacity_peak_refinement_uses_the_permitted_midpoint(self):
        c=self.config();c.optimizer.capacity_max_refinements=0
        z=np.linspace(0,c.device.length_m,5);widths=np.linspace(1.1e-6,1.8e-6,5)
        offsets=np.linspace(c.geometry.d_c2c_input_m,c.geometry.d_c2c_output_m,5)
        def row(width,points):return np.array([[1,8,10,100,1]],complex),0
        _,_,_,report=measure(c,widths,z,offsets,[1.31e-6],row)
        self.assertEqual(report['midpoint_peak_offset_m'],0)
        self.assertEqual(report['midpoint_common_peak_rad_per_m'],10)
        midpoint=c.device.length_m/2
        near=np.array([np.nextafter(midpoint,0),midpoint,np.nextafter(midpoint,np.inf)])
        np.testing.assert_array_equal(offset_mask(c,near,[-1e-9,0,1e-9]),np.eye(3,dtype=bool))

    def test_capacity_witness_and_continuous_geometry_obey_strict_half_signs(self):
        c=self.config();z=np.linspace(0,c.device.length_m,5)
        offsets=np.linspace(c.geometry.d_c2c_input_m,c.geometry.d_c2c_output_m,5)
        rows=np.ones((5,1,5),complex)*10
        evidence=capacity_path(rows,offsets,z,c)
        selected=np.asarray(evidence['capacity_witness_offset_m'])
        self.assertLess(selected[1],0);self.assertEqual(selected[2],0);self.assertGreater(selected[3],0)
        profile=AnchoredProfile(c.device.length_m,z,selected)
        validate_offset_profile(c,profile)
        dense=np.linspace(0,c.device.length_m,1001)
        self.assertTrue(np.all(profile(dense[dense<c.device.length_m/2])<0))
        self.assertTrue(np.all(profile(dense[dense>c.device.length_m/2])>0))
        rows[2,0,2]=np.nan
        with self.assertRaises(ValueError):capacity_path(rows,offsets,z,c)
        rows[2,0,2]=-10
        with self.assertRaisesRegex(ValueError,'positive-root'):capacity_path(rows,offsets,z,c)

    def test_early_crossing_zero_plateau_and_missing_midpoint_are_rejected(self):
        c=self.config();L=c.device.length_m;z=np.linspace(0,L,5)
        valid=np.linspace(c.geometry.d_c2c_input_m,c.geometry.d_c2c_output_m,5)
        for index,value in ((1,valid[3]),(1,0.),(2,valid[3]/10)):
            points=valid.copy();points[index]=value
            with self.assertRaisesRegex(ValueError,'signed-offset'):
                validate_offset_profile(c,AnchoredProfile(L,z,points))
        with self.assertRaisesRegex(ValueError,'exact midpoint'):
            validate_offset_profile(c,AnchoredProfile(L,[0,L*.4,L],
                [c.geometry.d_c2c_input_m,-1e-6,c.geometry.d_c2c_output_m]))

    def test_new_policies_complete_mandatory_synthetic_stages_and_reject_tampering(self):
        fixture=fixtures.SequentialAnchorTests();fixture.setUp()
        c=fixture.config;c.solver.coupling_branch_policy=PRINCIPAL_ROOT
        c.optimizer.offset_policy=SIGNED_OFFSETS;c.optimizer.target_policy='feasible_kappa_blackman_v1'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            result=optimize_profiles(CapacityBackend(),c,fixture.bank,fixture.endpoint)
        self.assertEqual(len(result.anchor_z_m),17);self.assertGreaterEqual(len(result.z_m),33)
        validate_solution(result,fixture.endpoint,c)
        validate_offset_profile(c,solution_profiles(c,result)[1])
        bad=copy.deepcopy(result);bad.d_c2c_control_m[8]=.1e-6
        with self.assertRaisesRegex(ValueError,'signed-offset'):validate_solution(bad,fixture.endpoint,c)
        bad=copy.deepcopy(result);bad.cross_coefficients[0][8].kappa*=-1
        with self.assertRaisesRegex(ValueError,'positive-root'):validate_solution(bad,fixture.endpoint,c)
        bad=copy.deepcopy(result);bad.sweep_report['capacity_selection'].pop('offset_policy')
        with self.assertRaisesRegex(ValueError,'numerical policies'):validate_solution(bad,fixture.endpoint,c)


if __name__=='__main__':unittest.main()
