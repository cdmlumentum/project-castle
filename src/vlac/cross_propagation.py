"""Explicit cross-state-only Block 4, using a checksummed Block 2 input.

This scoped artifact is separate from the ordinary two-state Block 4 handoff.
The propagation algorithm and acceptance gates are shared with that workflow.
"""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import time

import numpy as np

from .block_io import clean, digest, geometry_data, load_block, source_record, write_json
from .propagate import propagate_state
from .runtime import output_attempt, overall_status, resolve_published

FORMAT = 'vlac_cross_state_propagation_v1'


def _content_id(value):
    return digest({key:value[key] for key in ('source','propagation_settings','payload')})


def load_cross_result(directory, config):
    """Check the scoped artifact and its unchanged, standard Block 2 input."""
    out = resolve_published(directory)
    value = json.loads((out/'block4_cross_result.json').read_text(encoding='utf-8'))
    expected = value.pop('sha256', None)
    if (value.get('format') != FORMAT or value.get('schema_version') != 1
            or value.get('block') != 4 or value.get('status') != 'complete'
            or value.get('propagation_states') != ['cross'] or expected != digest(value)):
        raise ValueError('Unsupported, incomplete or corrupt cross-only propagation result')
    value['sha256'] = expected
    if value.get('content_id') != _content_id(value):
        raise ValueError('Cross-only propagation content identity mismatch')
    endpoint, solution, _, upstream = load_block(out/'input',2,config)
    if (upstream['sha256'] != value['source']['sha256']
            or geometry_data(config,endpoint,solution) != value['payload']['geometry']):
        raise ValueError('Cross-only propagation input or frozen geometry mismatch')
    rows = value['payload']['performance']
    expected_cases = {(float(w),'upper') for w in solution.wavelengths_m} | {
        (float(w),'lower') for w in solution.wavelengths_m}
    if (len(rows) != len(expected_cases) or any(r['state'] != 'cross' for r in rows)
            or {(r['wavelength_m'],r['launch_layer']) for r in rows} != expected_cases
            or not all(np.all(np.isfinite([r[k] for k in
                ('desired_power','undesired_power','guided_output_power')])) for r in rows)):
        raise ValueError('Invalid cross-only performance cases')
    return value


def run_cross_only(config, output, profile_dir, *, validation_only=False):
    started = time.monotonic()
    endpoint, solution, _, upstream = load_block(profile_dir,2,config)
    from .progress import ProgressReporter
    from .block_exports import export_profiles
    from .export import _write_csv
    with output_attempt(output,'vlac block4 cross_state_only_v1') as out:
        progress = ProgressReporter('vlac block4 cross_state_only_v1',out,context={'block':4,'states':['cross']})
        try:
            rows = propagate_state(solution.z_m,solution.cross_coefficients,solution.wavelengths_m,
                state='cross',settings=config.propagation,progress=progress)
            finite = all(np.all(np.isfinite([r[k] for k in
                ('desired_power','undesired_power','guided_output_power')])) for r in rows)
            if not finite:
                raise ValueError('Propagation produced non-finite output powers; review coefficients or integration resolution')
            converged = all(r['integration_converged'] for r in rows)
            gain = any(r['guided_output_power'] > 1+max(1e-6,10*config.propagation.power_convergence_rtol) for r in rows)
            report = {'block':4,'method':'cross_state_only_v1',
                'status':'passed' if converged and not gain else 'review',
                'execution_completed':True,'propagation_states':['cross'],
                'integration_converged':converged,'finite_output_powers':finite,
                'significant_guided_power_above_one':gain,'performance_cases':len(rows),
                'mode_required_for_block4':False,'mode_launched_this_command':False,'fresh_fde_calls':0,
                'upstream_validation':upstream['validation'],
                'scope':'Cross-state two-mode RK4 propagation from saved Block 2 coefficients; both input launches.',
                'full_device_validation':False,'transverse_mesh_convergence_established':False,
                'note':'Integration convergence is separate from inherited coefficient interpolation and target-fit review. No bar-state or bandwidth result.'}
            report['overall_status'] = overall_status(report)
            summary_rows = []
            for wave in solution.wavelengths_m:
                selected = [r for r in rows if r['wavelength_m'] == wave]
                summary_rows.append({'state':'cross','wavelength_nm':float(wave*1e9),
                    'il_worst_launch_db':max(r['il_db'] for r in selected),
                    'xt_worst_launch_db':max(r['xt_db'] for r in selected),
                    'minimum_guided_output_power':min(r['guided_output_power'] for r in selected),
                    'maximum_guided_output_power':max(r['guided_output_power'] for r in selected)})
            _write_csv(out/'performance_by_launch.csv',list(rows[0]),rows)
            _write_csv(out/'performance_summary.csv',list(summary_rows[0]),summary_rows)
            export_profiles(out,config,endpoint,solution)
            (out/'input').mkdir()
            input_path = resolve_published(profile_dir)
            if input_path.is_dir():
                input_path = input_path/'block2_result.json'
            shutil.copy2(input_path,out/'input/block2_result.json')
            value = {'format':FORMAT,'schema_version':1,'block':4,'status':'complete',
                'propagation_states':['cross'],'created_utc':datetime.now(timezone.utc).isoformat(),
                'source':source_record(upstream),'propagation_settings':asdict(config.propagation),
                'config':config.as_dict(),'payload':{'geometry':geometry_data(config,endpoint,solution),
                    'performance':clean(rows)},'validation':report,
                'implementation':{'propagation_module_sha256':hashlib.sha256(Path(__file__).with_name('propagate.py').read_bytes()).hexdigest(),
                    'entry_point_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
            value['content_id'] = _content_id(value)
            value['sha256'] = digest(value)
            write_json(out/'block4_cross_result.json',value)
            load_cross_result(out,config)
            write_json(out/'configuration.json',config.as_dict())
            write_json(out/'block4_summary.json',report)
            if validation_only:
                write_json(out/'block4_validation_report.json',report)
            write_json(out/'metadata.json',{'command':'vlac block4 --profile-dir',
                'blocks_executed_this_command':[4],'propagation_states':['cross'],
                'mode_launched_this_command':False,'fresh_fde_calls':0,
                'elapsed_seconds':time.monotonic()-started,'loaded_upstream':source_record(upstream),
                'block_validation':report})
            progress.finish()
        except BaseException as exc:
            progress.fail(exc)
            raise
    return value
