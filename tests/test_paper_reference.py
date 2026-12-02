"""Paper model contracts; endpoint integration fixture is explicitly SYNTHETIC."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np

from vlac.config import load_config
from vlac.geometry import make_geometry,rectangles_for_cross_section
from vlac.materials import build_material_bank,material_report
from vlac.native_mode import config_payload
from vlac.native_backend import native_script
from vlac.paper_reference import PAPER_STACK,LEGACY_STACK,geometry_signature,upper_search_index
from vlac.block_io import physics_signature
from vlac.fixed_endpoint_betas import run
from vlac.modes import ModeSnapshot

ROOT=Path(__file__).resolve().parents[1]


class PaperReferenceTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config(ROOT/'config/paper_vertical_1550.json')

    def test_material_anchors_and_native_payload_match(self):
        bank=build_material_bank(self.config)
        self.assertEqual([bank.sin.index(1.55e-6).real,bank.silica.index(1.55e-6).real,
            bank.spacer.index(1.55e-6).real],[1.90,1.44,1.47])
        self.assertTrue(bank.substrate_present)
        report=material_report(bank,np.array([1.55e-6]))
        self.assertTrue(report['silicon']['mode_used_in_fde'])
        payload=config_payload(self.config)
        for name,model in [('sin_table',bank.sin),('silica_table',bank.silica),
                           ('spacer_table',bank.spacer),('silicon_table',bank.silicon)]:
            np.testing.assert_allclose(payload[name][:,1],model.index(1.55e-6)**2)
        self.assertEqual(payload['paper_reference'],1)

    def test_actual_stack_boundaries_and_native_scene_contract(self):
        g=make_geometry(self.config.geometry,w1_m=.9e-6,h_rib_m=175e-9,h_gap_m=1e-6,
            d_c2c_m=-5e-6,state='cross',liquid_index=1.55)
        rects={r.name:r for r in rectangles_for_cross_section(g,x_span_m=26e-6,y_min_m=-3.5e-6,y_max_m=4.7e-6)}
        self.assertNotIn('buried_oxide_and_gap',rects)
        for name,lo,hi in [('silicon_substrate',-3.5e-6,-3e-6),('bottom_oxide',-3e-6,0),
                           ('spacer_oxide',0,1.35e-6),('upper_liquid_cladding',1.35e-6,4.7e-6)]:
            r=rects[name]
            self.assertAlmostEqual(r.y_center_m-r.y_span_m/2,lo,places=15)
            self.assertAlmostEqual(r.y_center_m+r.y_span_m/2,hi,places=15)
            self.assertIn(f'vlac_rectangle("{name}"',native_script('vlac_core.lsf'))
        self.assertAlmostEqual(g.upper_bottom_y_m-g.lower_top_y_m,1e-6,places=15)

    def test_reference_scope_and_legacy_handoff_separation(self):
        for changed in [replace(self.config,device=replace(self.config.device,target_wavelength_m=1.31e-6)),
                        replace(self.config,materials=replace(self.config.materials,temperature_k=300))]:
            with self.assertRaises(ValueError):changed.validate()
        legacy=load_config(ROOT/'config/native.json')
        self.assertEqual(legacy.geometry.stack_model,LEGACY_STACK)
        self.assertNotIn('stack_model',physics_signature(legacy,1)['geometry'])
        self.assertNotIn('stack_model',geometry_signature(legacy.as_dict()['geometry']))
        self.assertEqual(physics_signature(self.config,1)['geometry']['stack_model'],PAPER_STACK)
        self.assertIsNone(build_material_bank(legacy).spacer)
        self.assertNotIn('stack_model',legacy.as_dict()['geometry'])
        for width,liquid,expected in [(.9e-6,1.55,1.6),(1.6e-6,1.55,1.65),
                                      (.9e-6,1.37,1.55),(1.6e-6,1.37,1.6)]:
            self.assertAlmostEqual(upper_search_index(width,liquid),expected)

    def test_fixed_endpoint_diagnostic_has_no_search_or_block1_handoff(self):
        config=self.config
        class SyntheticEndpointBackend:
            def __init__(self,*args,**kwargs):
                self.config=config;self._session=None;self.solves=0
                self.x_span_m=26e-6;self.y_min_m=-3.5e-6;self.y_max_m=4.7e-6
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def preflight(self,wave):pass
            def _budget(self):return SimpleNamespace(solves=self.solves)
            def endpoint_isolated_domain_info(self,**kwargs):
                return {'x_span_m':self.x_span_m,'y_min_m':self.y_min_m,'y_max_m':self.y_max_m,'coordinate_frame':'global'}
            def solve_isolated_mode(self,g,wave,*,guide,**kwargs):
                self.solves+=1
                n=(1.65+.10*(g.w1_m-.9e-6)/.7e-6 if g.state=='cross' else 1.60+.05*(g.w1_m-.9e-6)/.7e-6) if guide=='upper' else 1.70
                ex=np.ones((config.solver.tracking_grid_nx,config.solver.tracking_grid_ny),dtype=complex)
                ex/=np.linalg.norm(ex)
                return ModeSnapshot(complex(n),ex,np.zeros_like(ex),1.,.8,'SYNTHETIC'),1.
        with tempfile.TemporaryDirectory() as tmp:
            report=run(config,tmp,.9e-6,1.6e-6,backend_factory=SyntheticEndpointBackend)
            self.assertEqual(len(report['endpoint_records']),4)
            self.assertFalse(report['endpoint_search_performed'])
            self.assertFalse(report['block1_handoff_published'])
            self.assertFalse((Path(tmp)/'block1_result.json').exists())
            self.assertTrue((Path(tmp)/'endpoint_betas_linear.png').exists())
