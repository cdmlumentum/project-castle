"""Bounded common-core/gap mesh assessment, not a Block 0 certificate."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np

from .block0 import (NativeEvaluator, base_profiles, comparison_grid,
                     compare_samples, domain_reference_profile)
from .block_io import digest, write_json
from .ratio_refinement import NumericalResolutionError, ratio_metrics

METHOD = 'focused_common_core_gap_mesh_v1'
SEEDS = (.9358771158340885e-6, 1.3458227080677202e-6, 1.1069985555218707e-6)


def common_mesh_evidence(value, case, config, profile):
    """Reject coefficient subtraction on differing actual field-coordinate grids."""
    grids = value['actual_mesh']
    if len(grids) != 4:
        raise ValueError('Four modal meshes required for common-grid extraction.')
    axes = []
    for axis in ('x', 'y'):
        vectors = [np.asarray(m.get('grid_'+axis+'_m', []), dtype=float).ravel() for m in grids]
        if any(len(v) < 3 or not np.all(np.isfinite(v)) or np.any(np.diff(v) <= 0) for v in vectors):
            raise ValueError('Missing or invalid native mesh coordinates.')
        if any(v.shape != vectors[0].shape or not np.allclose(v, vectors[0], rtol=0., atol=1e-18)
               for v in vectors[1:]):
            raise NumericalResolutionError('Isolated and coupled solves used different actual '+axis+' meshes.')
        axes.append(vectors[0])
    x, y = axes
    # Check the requested overrides were actually honoured, not blocked by a
    # global minimum mesh step or an ignored native property.
    def max_inside(v, lo, hi):
        mask = (v[:-1] >= lo-1e-18) & (v[1:] <= hi+1e-18)
        return float(np.max(np.diff(v)[mask])) if mask.any() else float('inf')
    g = config.geometry
    bounds = [(0., g.w1_lower_m), (case['d_c2c_m'], case['w1_m'])]
    core_dx = [max_inside(x, c-w/2, c+w/2) for c, w in bounds]
    stack_dy = max_inside(y, 0., 2*g.h_wg_m+case['h_gap_m'])
    if max(core_dx) > profile.local_dx_m*1.02 or stack_dy > profile.stack_dy_m*1.02:
        raise NumericalResolutionError('Actual local mesh did not meet the requested core/gap steps.')
    return dict(passed=True, coordinate_id=digest([x.tolist(), y.tolist()]),
                nx=len(x)-1, ny=len(y)-1, field_grid_cells=(len(x)-1)*(len(y)-1),
                maximum_core_dx_m=core_dx, maximum_stack_dy_m=stack_dy)


def sections(config, *, state='cross'):
    return [dict(w1_m=w, d_c2c_m=d, wavelength_m=config.device.target_wavelength_m,
                 h_gap_m=config.geometry.h_gap_bounds_m[0], h_rib_m=config.geometry.h_rib_bounds_m[0], state=state)
            for w, d in zip(SEEDS, (config.geometry.d_c2c_input_m, config.geometry.d_c2c_output_m, 0.))]


def study(backend, config, out, progress, report):
    evaluator = NativeEvaluator(config, backend)
    base = base_profiles(config)['coupled']
    base = replace(base, **comparison_grid(config, base, 'coupled'))
    cases = sections(config)
    values = {}

    def save():
        report.update(charged_fde_calls=backend._budget().solves,
                      elapsed_seconds=time.monotonic()-report['_started'])
        write_json(out/'local_mesh_study.json', {k:v for k,v in report.items() if k != '_started'})

    def sample(name, profile, selected_cases=None):
        current = cases if selected_cases is None else selected_cases
        progress.note('Local-mesh profile '+name, force=True)
        row = dict(profile=asdict(profile), cases=current, samples=[], complete=False)
        report['profiles'][name] = row
        values[name] = []
        save()
        for index, case in enumerate(current):
            save()  # Last committed budget excludes the current reserved native sample.
            value = evaluator('coupled', case, profile)
            np.savez_compressed(out/f'mesh_{name}_{index}.npz', **value)
            summary = {key:value[key] for key in ('neff','te','delta_beta','kappa','flag','solves','elapsed_seconds','actual_mesh')}
            if profile.local_mesh_policy == 'common_core_gap_v1':
                summary['common_mesh'] = common_mesh_evidence(value, case, config, profile)
            row['samples'].append(summary)
            values[name].append(value)
            save()
            progress.note(f'{name} section {index+1}/{len(current)}: delta={value["delta_beta"].real:.9g}, '
                          f'kappa={value["kappa"].real:.9g}, {value["elapsed_seconds"]:.1f}s', force=True)
        row['complete'] = True
        if selected_cases is None:
            row['metrics'] = ratio_metrics(values[name][2]['kappa'], values[name][0]['delta_beta'], values[name][1]['delta_beta'])
        save()

    def compare(a, b, require=True):
        checks = [compare_samples(config, x, y) for x, y in zip(values[a], values[b])]
        if len(values[a]) != len(values[b]):
            raise ValueError('Mesh comparison case-count mismatch.')
        ra, rb = report['profiles'][a], report['profiles'][b]
        shift = abs(ra['metrics']['ratio']-rb['metrics']['ratio']) if 'metrics' in ra and 'metrics' in rb else None
        row = dict(actual=a, reference=b, checks=checks, absolute_ratio_change=shift,
                   passed=all(c['passed'] for c in checks) and (shift is None or shift < .00025))
        report['comparisons'].append(row)
        save()
        if require and not row['passed']:
            raise NumericalResolutionError(f'Local-mesh convergence gate failed: {a} versus {b}. No tolerance was relaxed.')
        return row['passed']

    try:
        sample('uniform_baseline', base)
        coarse = replace(base, local_mesh_policy='common_core_gap_v1', local_dx_m=20e-9,
                         local_dy_m=10e-9, stack_dy_m=10e-9, local_padding_m=.4e-6)
        sample('local_20_10', coarse)
        sample('x_10_10', replace(coarse, local_dx_m=10e-9))
        compare('local_20_10', 'x_10_10', False)
        sample('y_20_5', replace(coarse, local_dy_m=5e-9, stack_dy_m=5e-9))
        compare('local_20_10', 'y_20_5', False)
        middle = replace(coarse, local_dx_m=10e-9, local_dy_m=5e-9, stack_dy_m=5e-9)
        finer = replace(coarse, local_dx_m=5e-9, local_dy_m=2.5e-9, stack_dy_m=2.5e-9)
        sample('local_10_5', middle)
        first_pass = compare('local_20_10', 'local_10_5', False)
        sample('local_5_2p5', finer)
        compare('local_10_5', 'local_5_2p5')
        # One finer passing comparison is only scoped evidence, not the full
        # two-consecutive-reference/envelope calibration certificate.
        report['consecutive_combined_mesh_comparisons_passed'] = 2 if first_pass else 1
        selected, selected_name = middle, 'local_10_5'
        report['selected_profile'] = asdict(selected)
        for padding in (.6e-6, .8e-6):
            name = f'buffer_{padding*1e6:g}'
            sample(name, replace(selected, local_padding_m=padding))
            compare(selected_name, name)
        for name, p in [('background_x2', replace(selected, dx_m=base.dx_m/2)),
                        ('background_y2', replace(selected, dy_m=base.dy_m/2)),
                        ('background_xy2', replace(selected, dx_m=base.dx_m/2, dy_m=base.dy_m/2))]:
            sample(name, p)
            compare(selected_name, name)
        # Preserve background lattice registration; actual grids are exported.
        # Nonuniform transition lines may still move: any optical discrepancy
        # fails the gate rather than being excused as padding-only motion.
        for axis in ('domain_x', 'domain_top', 'domain_bottom'):
            for factor in (1.25, 1.5):
                name = f'{axis}_{factor}'
                sample(name, domain_reference_profile(config, selected, 'coupled', axis, factor))
                compare(selected_name, name)
        sample('pml_guard', replace(selected, pml_layers=selected.pml_layers+config.convergence.pml_test_extra_layers))
        compare(selected_name, 'pml_guard')
        extra = sections(config, state='bar')
        extra += [dict(cases[2], w1_m=(SEEDS[i]+SEEDS[2])/2,
                       d_c2c_m=(-2.5e-6 if i == 0 else 2.5e-6)) for i in range(2)]
        sample('state_offset_selected', selected, extra)
        sample('state_offset_finer', finer, extra)
        compare('state_offset_selected', 'state_offset_finer')
        # Short direct perturbations expose mesh registration steps without
        # interpreting the original aligned seed as an optimized phase match.
        probes = [dict(cases[2], w1_m=SEEDS[2]+dw, d_c2c_m=do)
                  for dw, do in ((-1e-9,0.),(1e-9,0.),(0.,-50e-9),(0.,50e-9))]
        sample('perturbations_selected', selected, probes)
        sample('perturbations_finer', finer, probes)
        compare('perturbations_selected', 'perturbations_finer')
        # Independent fresh timing repeats on the same actual section.
        sample('timing_baseline', base, [cases[2], cases[2]])
        sample('timing_selected', selected, [cases[2], cases[2]])
        report.update(status='scoped_checks_passed', execution_completed=True, passed=True,
                      production_settings_changed=False,
                      next_step='Re-find phase match and optimize endpoints under an explicitly validated production profile; do not silently attach a Block 0 certificate.')
        save()
    finally:
        evaluator.close()
        save()


def make_plot(out, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [(n, r) for n,r in report['profiles'].items() if r.get('complete') and 'metrics' in r]
    if not rows:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10,7), constrained_layout=True)
    names = [n for n,_ in rows]
    for i, label in enumerate(('Input', 'Output', 'Aligned seed')):
        axes[0].plot(names, [r['samples'][i]['delta_beta'].real/1000 for _,r in rows], 'o-', label=label)
    axes[0].set_ylabel('Re delta beta (10³ rad/m)'); axes[0].legend()
    axes[1].plot(names, [r['metrics']['ratio'] for _,r in rows], 'o-')
    axes[1].axhline(.5, color='black', linestyle='--', label='Desired ratio')
    axes[1].set_ylabel('Fixed-seed Re kappa / endpoint peak detuning')
    for ax in axes:
        ax.grid(alpha=.25); ax.tick_params(axis='x', rotation=35)
    fig.suptitle('1310 nm, 0.7 µm gap: local mesh assessment\nFixed geometries; not endpoint optimization or physical validation')
    fig.savefig(out/'mesh_comparison.png', dpi=160)
    fig.savefig(out/'mesh_comparison.pdf')
    plt.close(fig)


def main(argv=None):
    from .config import load_config
    from .native_backend import NativeLumapiBackend
    from .runtime import RunBudget, output_attempt, BudgetExceeded
    from .progress import ProgressReporter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if config.solver.calibration is not None or config.solver.endpoint_compact_x:
        raise ValueError('Fresh full-domain configuration without a borrowed certificate required.')
    if config.execution.max_seconds is None or config.execution.max_solves is None:
        raise ValueError('Explicit finite time and solve budgets required.')
    root = Path(args.out).resolve()
    with output_attempt(root, 'vlac local-mesh-study') as out:
        progress = ProgressReporter('vlac local-mesh-study', out)
        backend = NativeLumapiBackend(config, cache_path=root/'cache/native_fde_cache.sqlite', progress=progress)
        backend.budget = RunBudget(config.execution)
        report = dict(method=METHOD, status='running', passed=False, execution_completed=False,
                      _started=time.monotonic(), profiles={}, comparisons=[],
                      full_envelope_transverse_convergence_established=False,
                      physical_validation_established=False, block0_certificate_issued=False,
                      geometries_held_fixed=True, endpoint_optimization_run=False,
                      ratio_scope='Fixed aligned seed, not a reoptimized phase match or global kappa maximum')
        try:
            with backend:
                progress.start_stage('Native preflight'); backend.preflight(config.device.target_wavelength_m); progress.finish_stage()
                progress.start_stage('Common core/gap mesh comparisons')
                study(backend, config, out, progress, report)
                progress.finish_stage(); progress.finish()
        except Exception as exc:
            report.update(status='blocked_numerical' if isinstance(exc, NumericalResolutionError) else
                          'incomplete_budget' if isinstance(exc, BudgetExceeded) else 'failed_execution',
                          error=f'{type(exc).__name__}: {exc}')
            progress.fail(exc)
            raise
        finally:
            report.update(charged_fde_calls=backend.budget.solves, elapsed_seconds=time.monotonic()-report.pop('_started'))
            write_json(out/'local_mesh_study.json', report)
            make_plot(out, report)
    return 0
