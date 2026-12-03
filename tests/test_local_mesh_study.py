"""Synthetic mesh/protocol fixtures only; these tests never launch MODE."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vlac.block0 import SolverProfile, NativeEvaluator, base_profiles, mesh_override_script
from vlac.config import load_config
from vlac.geometry import make_geometry
from vlac.local_mesh_study import common_mesh_evidence, sections
from vlac.native_backend import NativeLumapiBackend
from vlac.ratio_refinement import NumericalResolutionError

ROOT = Path(__file__).resolve().parents[1]


class LocalMeshTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT/'config/native_1310_gap0700.json')
        self.profile = replace(base_profiles(self.config)['coupled'], local_mesh_policy='common_core_gap_v1',
                               local_dx_m=20e-9, local_dy_m=10e-9, stack_dy_m=10e-9)
        self.case = sections(self.config)[0]

    def test_shared_mesh_keeps_both_ridges_and_explicit_stack_when_one_ridge_disabled(self):
        c = self.case
        g = make_geometry(self.config.geometry, **{k:c[k] for k in ('w1_m','d_c2c_m','h_gap_m','h_rib_m','state')}, liquid_index=1.55)
        scripts = [mesh_override_script(self.profile,g,*enabled) for enabled in ((True,False),(False,True),(True,True))]
        self.assertEqual(scripts[0], scripts[1]); self.assertEqual(scripts[1], scripts[2])
        text = '\n'.join(scripts[0])
        for name in ('vlac_local_1','vlac_local_2','vlac_stack_mesh'):
            self.assertIn(name,text)
        self.assertIn('set("x span",2.6e-05)',text)

    def test_actual_mesh_mismatch_and_ignored_override_are_rejected(self):
        x = np.linspace(-13e-6,13e-6,2601)
        y = np.linspace(-3.5e-6,4.7e-6,1641)
        value = {'actual_mesh':[{'grid_x_m':x.copy(),'grid_y_m':y.copy()} for _ in range(4)]}
        evidence = common_mesh_evidence(value,self.case,self.config,self.profile)
        self.assertTrue(evidence['passed'])
        shifted = deepcopy(value); shifted['actual_mesh'][1]['grid_x_m'] += 1e-10
        with self.assertRaisesRegex(NumericalResolutionError,'different actual x'):
            common_mesh_evidence(shifted,self.case,self.config,self.profile)
        coarse = {'actual_mesh':[{'grid_x_m':x[::10], 'grid_y_m':y[::10]} for _ in range(4)]}
        with self.assertRaisesRegex(NumericalResolutionError,'requested core/gap'):
            common_mesh_evidence(coarse,self.case,self.config,self.profile)

    def test_cache_retains_disabled_ridge_geometry_for_common_mesh(self):
        backend = object.__new__(NativeLumapiBackend)
        backend.config = self.config; backend.script_hash='SYNTHETIC_TEST'
        req = {'geometry':dict(w1_m=1e-6,w2_m=1.5e-6,d_c2c_m=0.,state='cross'),
               'upper':False,'lower':True,'compact':False,'wavelength':1.31e-6}
        changed = deepcopy(req); changed['geometry']['w1_m']=1.1e-6
        with patch.object(backend,'native_config',return_value={'full_profile':self.profile.native()}):
            self.assertNotEqual(backend._raw_key(req),backend._raw_key(changed))
            changed['geometry']['w1_m']=1e-6; changed['geometry']['d_c2c_m']=2e-6
            self.assertNotEqual(backend._raw_key(req),backend._raw_key(changed))
        with patch.object(backend,'native_config',return_value={}):
            self.assertEqual(backend._raw_key(req),backend._raw_key(changed))

    def test_cache_profile_steps_change_identity(self):
        backend = object.__new__(NativeLumapiBackend)
        backend.config=self.config; backend.script_hash='SYNTHETIC_TEST'
        req={'geometry':dict(w1_m=1e-6,w2_m=1.5e-6,d_c2c_m=0.,state='cross'),
             'upper':True,'lower':True,'compact':False,'wavelength':1.31e-6}
        with patch.object(backend,'native_config',return_value={'full_profile':self.profile.native()}):
            one=backend._raw_key(req)
        with patch.object(backend,'native_config',return_value={'full_profile':replace(self.profile,stack_dy_m=5e-9).native()}):
            self.assertNotEqual(one,backend._raw_key(req))

    def test_failed_native_packet_charges_full_reservation(self):
        backend=Mock()
        backend.session.getv.side_effect=['', {'ok':0.,'solves':0.,'error':'SYNTHETIC_FAILURE'}]
        evaluator=NativeEvaluator(self.config,backend); evaluator.functions_loaded=True
        profile=replace(self.profile,tracking_x_span_m=26e-6,tracking_y_min_m=-3.5e-6,
                        tracking_y_max_m=4.7e-6,tracking_nx=17,tracking_ny=17)
        with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_FAILURE'):
            evaluator('coupled',self.case,profile)
        backend._budget.return_value.consume.assert_called_once_with(3*(1+self.config.solver.zero_mode_retries))

    def test_unknown_or_incomplete_mesh_policies_are_not_silently_accepted(self):
        with self.assertRaises(ValueError): replace(self.profile,local_mesh_policy='unknown')
        with self.assertRaises(ValueError): replace(self.profile,stack_dy_m=0.)
        with self.assertRaises(ValueError): replace(self.profile,local_padding_m=-1.)


if __name__ == '__main__':
    unittest.main()
