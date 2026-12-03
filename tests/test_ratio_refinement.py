"""Synthetic scalar tests; no optical evidence is generated here."""
import unittest
import tempfile
from unittest.mock import Mock,patch
from dataclasses import replace
from pathlib import Path

from vlac.ratio_refinement import (ratio_metrics, within_launch_tolerance, profile_config,
                                   focused_study, NumericalResolutionError)
from vlac.config import load_config
from vlac.block0 import base_profiles, domain_reference_profile


class RatioRefinementTests(unittest.TestCase):
    def test_literal_peak_and_relative_one_percent(self):
        m=ratio_metrics(26.,-50.,52.)
        self.assertEqual(m['ratio'],.5)
        self.assertAlmostEqual(m['objective'],2/52)
        self.assertTrue(within_launch_tolerance(m))
        self.assertFalse(within_launch_tolerance(ratio_metrics(26.3,-50.,52.)))
        self.assertTrue(within_launch_tolerance(ratio_metrics(26.2,-50.,52.)))

    def test_invalid_signs_and_complex_real_part(self):
        for args in ((0,-1,1),(1,1,2),(1,-1,-2),(float('nan'),-1,1)):
            with self.assertRaises(ValueError):ratio_metrics(*args)
        self.assertEqual(ratio_metrics(1+4j,-2+3j,2+1j)['ratio'],.5)

    def test_fixed_lattice_profile_survives_config_roundtrip(self):
        root=Path(__file__).resolve().parents[1]
        c=load_config(root/'config/native_1310_gap0700.json')
        p=base_profiles(c)['coupled']
        p=replace(p,dx_m=p.dx_m/2,dy_m=p.dy_m/2)
        for axis in ('domain_x','domain_top','domain_bottom'):
            p=domain_reference_profile(c,p,'coupled',axis,1.25)
        actual=base_profiles(profile_config(c,p))['coupled']
        self.assertEqual((actual.nx,actual.ny),(p.nx,p.ny))
        self.assertAlmostEqual(actual.dx_m,p.x_span_m/p.nx,places=18)
        self.assertAlmostEqual(actual.dy_m,(p.y_max_m-p.y_min_m)/p.ny,places=18)

    def test_failed_mesh_gate_preserves_actual_end_positions_and_blocks_selection(self):
        c=load_config(Path(__file__).resolve().parents[1]/'config/native_1310_gap0700.json')
        backend=Mock();backend._budget.return_value.solves=0
        requests=[]
        class SyntheticEvaluator:
            def __init__(self,*args):pass
            def __call__(self,kind,case,profile):
                requests.append((kind,case.copy()))
                d=case['d_c2c_m']
                return dict(delta_beta=-2 if d<0 else 2 if d>0 else 0,kappa=1,flag='ok')
            def close(self):pass
        with tempfile.TemporaryDirectory() as temp, patch('vlac.block0.NativeEvaluator',SyntheticEvaluator), \
                patch('vlac.block0.compare_samples',return_value={'passed':False}):
            with self.assertRaises(NumericalResolutionError):
                focused_study(backend,c,Path(temp),(.94e-6,1.34e-6),1.1e-6,Mock())
            self.assertTrue((Path(temp)/'numerical_study.json').is_file())
        self.assertTrue(all(kind=='coupled' for kind,_ in requests))
        self.assertEqual([r['d_c2c_m'] for _,r in requests[:3]],[-5e-6,5e-6,0.])

if __name__=='__main__':unittest.main()
