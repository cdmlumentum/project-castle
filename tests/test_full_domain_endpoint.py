"""Synthetic optical fixtures only. No MODE, convergence or physical evidence."""
from dataclasses import asdict,replace
from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import patch

import numpy as np

from test_efficiency import backend_without_mode,fixture_modes
from vlac.block0 import user_local_profile
from vlac.block_io import physics_signature
from vlac.config import load_config
from vlac.full_domain_endpoint import search_endpoints_full_domain
from vlac.materials import build_material_bank
from vlac.native_backend import NativeLumapiBackend

ROOT=Path(__file__).resolve().parents[1]


class SyntheticDirectBackend:
    """Geometry/state-dependent lower beta deliberately exposes unsafe reuse."""
    def __init__(self,config,changed_fresh=False):
        self.config=config;self.requests=[];self.audits=[];self.changed_fresh=changed_fresh;self.native_select_calls=0
    def _raw_request(self,geometry,wave,upper,lower):
        return dict(geometry=geometry,wave=wave,upper=upper,lower=lower)
    def _raw_packets(self,requests,use_cache=True):
        packets=[]
        for request in requests:
            self.requests.append((request,use_cache))
            g=request['geometry'];wave=request['wave']
            lower=1.8+g.w1_m*1000+g.d_c2c_m*100+g.liquid_index*.001
            delta=(g.w1_m-1e-6)*2e11+g.d_c2c_m*2e8+(0 if g.state=='cross' else 40000.)
            if not use_cache and self.changed_fresh is True:delta+=10.
            neff=lower+(delta*wave/(2*np.pi) if request['upper'] else 0)
            if not use_cache and self.changed_fresh=='imaginary':neff+=1e-8j
            mode=replace(fixture_modes()[0],neff=complex(neff),identity='SYNTHETIC_TEST_ONLY',
                         x_m=np.linspace(-13e-6,13e-6,16),y_m=np.linspace(-3.5e-6,4.7e-6,16),
                         center_x_m=g.d_c2c_m if request['upper'] else 0.)
            packets.append(dict(mode=asdict(mode),items=[asdict(mode)],n=1,request=request))
        return packets
    def require_shared_raw_mesh(self,raw,geometry):
        self.audits.append(geometry)
        return dict(passed=True,coordinate_id='SYNTHETIC_TEST_GRID')
    def _call_native(self,function,args):
        assert function=='vlac_select_isolated'
        self.native_select_calls+=1
        return dict(mode=args[0]['mode'],overlap=1.)
    def endpoint_isolated_domain_info(self,compact_x=False):
        return dict(compact_x_enabled=compact_x)
    def require_endpoint_consistency(self,result,progress=None):
        return dict(passed=True,scope='SYNTHETIC_TEST_ONLY')


class FullDomainEndpointTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config(ROOT/'config/native_1310_gap0700.json')
        self.config=replace(self.config,endpoint_search=replace(self.config.endpoint_search,
                            adaptive_initial_widths=5,adaptive_max_widths=13,adaptive_width_tolerance_m=50e-9))
        self.bank=build_material_bank(self.config)
    def test_explicit_profile_reaches_native_payload_without_certificate(self):
        backend=backend_without_mode(self.config,self.bank)
        from vlac.native_mode import config_payload
        payload=config_payload(self.config)
        self.assertNotIn('block0_certificate_id',payload)
        p=payload['full_profile']
        self.assertEqual(p['local_dx_m'],1e-8);self.assertEqual(p['local_dy_m'],1e-8)
        self.assertEqual(p['stack_dy_m'],1e-8);self.assertEqual(p['x_span_m'],26e-6)
        self.assertEqual(user_local_profile(self.config,4).local_dx_m,5e-9)
    def test_profile_changes_are_handoff_incompatible(self):
        other=replace(self.config,solver=replace(self.config.solver,local_dx_m=5e-9))
        self.assertNotEqual(physics_signature(self.config,1),physics_signature(other,1))
    def test_shared_centered_search_and_borrowed_certificate_are_rejected(self):
        other=replace(self.config,endpoint_search=replace(self.config.endpoint_search,method='adaptive_1d'))
        with self.assertRaises(ValueError):other.validate()
        other=replace(self.config,solver=replace(self.config.solver,calibration={}))
        with self.assertRaises(ValueError):other.validate()
    def test_lower_modes_follow_actual_width_offset_and_state_and_freshly_verify(self):
        backend=SyntheticDirectBackend(self.config)
        from vlac.tracking import select_isolated
        with tempfile.TemporaryDirectory() as folder,patch('vlac.endpoint_diagnostics.profile_packet',return_value={'SYNTHETIC_TEST_ONLY':True}),patch('vlac.tracking.select_isolated',wraps=select_isolated) as tracked:
            result=search_endpoints_full_domain(backend,self.config,self.bank,output_dir=folder)
            self.assertEqual(tracked.call_count,len(backend.requests))
            self.assertEqual(backend.native_select_calls,0)
            from vlac.blocks import export_endpoint
            with patch('vlac.endpoint_diagnostics.export_endpoint_diagnostics',return_value={'SYNTHETIC_TEST_ONLY':True}):
                export_endpoint(folder,self.config,result,backend_name='SYNTHETIC_TEST_ONLY',backend=backend)
            summary=json.loads((Path(folder)/'block1_summary.json').read_text())
            self.assertEqual(summary['status'],'review')
            self.assertFalse(summary['numerical_resolution']['block0_certificate_issued'])
        self.assertEqual(result.search_method,'full_domain_local_mesh_v1')
        self.assertLess(result.w1_input_m,result.w1_output_m)
        self.assertEqual(len(result.endpoint_records),4)
        lower=[r['geometry'] for r,_ in backend.requests if r['lower']]
        self.assertGreater(len({g.w1_m for g in lower}),4)
        self.assertEqual({g.d_c2c_m for g in lower},{-5e-6,5e-6})
        self.assertEqual({g.state for g in lower},{'cross','bar'})
        self.assertEqual(sum(not cached for _,cached in backend.requests),8)
        self.assertEqual(len(backend._block1_mode_profiles),8)
    def test_changed_fresh_coefficients_cannot_publish_an_endpoint(self):
        backend=SyntheticDirectBackend(self.config,changed_fresh=True)
        with tempfile.TemporaryDirectory() as folder,patch('vlac.endpoint_diagnostics.profile_packet',return_value={'SYNTHETIC_TEST_ONLY':True}):
            with self.assertRaisesRegex(RuntimeError,'did not reproduce'):
                search_endpoints_full_domain(backend,self.config,self.bank,output_dir=folder)

    def test_fresh_imaginary_beta_change_is_checked_even_when_detuning_cancels(self):
        backend=SyntheticDirectBackend(self.config,changed_fresh='imaginary')
        with tempfile.TemporaryDirectory() as folder,patch('vlac.endpoint_diagnostics.profile_packet',return_value={'SYNTHETIC_TEST_ONLY':True}):
            with self.assertRaisesRegex(RuntimeError,'did not reproduce'):
                search_endpoints_full_domain(backend,self.config,self.bank,output_dir=folder)

    def test_production_actual_mesh_equality_and_requested_steps_are_enforced(self):
        backend=object.__new__(NativeLumapiBackend);backend.config=self.config
        from vlac.python_pso import EndpointEvaluator
        checker=EndpointEvaluator(backend,self.config,self.bank)
        g=checker.geometry(1e-6,5e-6,'cross',1.31e-6)
        x=np.linspace(-13e-6,13e-6,2601);y=np.linspace(-3.5e-6,4.7e-6,1641)
        def packet(xx,yy):return {'items':[{'mesh':{'grid_x_m':xx,'grid_y_m':yy,
                              'actual_mesh_cells_x':len(xx)-1,'actual_mesh_cells_y':len(yy)-1}}]}
        self.assertTrue(backend.require_shared_raw_mesh([packet(x,y),packet(x,y)],g)['passed'])
        with self.assertRaisesRegex(ValueError,'mismatch'):
            backend.require_shared_raw_mesh([packet(x,y),packet(x+1e-9,y)],g)
        with self.assertRaisesRegex(ValueError,'requested local'):
            backend.require_shared_raw_mesh([packet(x[::5],y[::5]),packet(x[::5],y[::5])],g)

    def test_cli_publishes_complex_preflight_without_dropping_imaginary_parts(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from vlac import cli
        backend=SyntheticDirectBackend(self.config)
        with tempfile.TemporaryDirectory() as folder,patch('vlac.endpoint_diagnostics.profile_packet',return_value={'SYNTHETIC_TEST_ONLY':True}):
            result=search_endpoints_full_domain(backend,self.config,self.bank,output_dir=Path(folder)/'search')
            result.search_summary['endpoint_consistency']['coefficients']={'kappa':3.+2e-6j}
            config_path=Path(folder)/'config.json';config_path.write_text(json.dumps(self.config.as_dict()))
            stub=SimpleNamespace(backend_name='SYNTHETIC_TEST_ONLY',preflight=lambda wave:None)
            with patch.object(cli,'_backend',return_value=nullcontext(stub)),patch.object(cli,'search_endpoints',return_value=result),patch.object(cli,'build_material_bank',return_value=self.bank),patch('vlac.endpoint_diagnostics.export_endpoint_diagnostics',return_value={'SYNTHETIC_TEST_ONLY':True}):
                output=cli.run_endpoint_only(config_path,Path(folder)/'export')
            summary=json.loads((output/'endpoint_summary.json').read_text())
            self.assertEqual(summary['search_summary']['endpoint_consistency']['coefficients']['kappa'],{'real':3.,'imag':2e-6})
            self.assertEqual(summary['status'],'review')
            self.assertEqual(json.loads((output/'latest.json').read_text())['status'],'complete')


if __name__=='__main__':unittest.main()
