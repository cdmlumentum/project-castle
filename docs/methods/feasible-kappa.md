# Capacity-based Blackman coupling targets

The default design now uses [one wavelength at 1310 nm](single-wavelength.md).
The same capacity construction also supports explicit historical two-edge designs.

`feasible_kappa_blackman_v1` is the explicit target policy in the standard
`default.json`, `native.json` and `native_sweep.json` configs. Both
`sequential_17_anchor_v1` (new default) and `sweep_anchored_v1` support it; the former
uses [17 mandatory frozen geometry knots](sequential-17-anchors.md). Configs that omit the policy
retain `fixed_ratio_blackman_v1`, including historical handoffs. Use
`config/native_sweep_fixed_ratio.json` to explicitly retain the old sweep target.

The new policy preserves the Block 1 detuning amplitude D and all optimized
endpoint widths, heights, gap, materials, mesh and mode-tracking settings:

```
delta_target(z) = -D*cos(theta(z))
kappa_target(z) = K*sin(theta(z))
K_requested = optimizer.requested_kappa_over_delta * D
K = min(K_requested, K_capacity)
```

The requested ratio defaults to 0.5 (inverse D/K = 2). Only the coupling target
is rescaled. Optical coefficients, imaginary coupling, and negative coupling
squares are never rescaled, clipped or discarded. A zero/invalid capacity is a
failure, not permission to construct a zero target or divide by a zero scale.

## Order of calculation and capacity definition

1. Run strict endpoint preflight and the existing isolated-width sweep. Select
   the detuning width anchors with the fixed endpoints. Include z=L/2 explicitly,
   even if the requested initial z sample count is even.
2. Before fitting offsets, evaluate the midpoint-width signed offset row first,
   at the configured design wavelength(s). Include the aligned position when permitted. Then
   obtain the rows at the other selected widths. Reuse complete tracked rows and
   exact-key native raw packets; a universal width-independent offset row is not
   substituted.
3. At each directly sampled offset, take the smaller real coupling across the
   wavelengths sharing that *same offset*. Finite, valid tracked samples are
   required. Samples with imaginary coupling exceeding existing coefficient
   `atol + rtol*abs(Re(kappa))` cannot establish real-target capacity; their full
   complex values remain in the optical table and objective.
4. Divide each interior row's common coupling by `sin(theta(z))`. A finite-grid
   bottleneck path finds the largest amplitude supported by these upper envelopes
   along an ordered offset path connecting the exact endpoints and respecting
   configured secant slope limits. Zero-target endpoints constrain connectivity,
   not the amplitude division. This is a sampled construction bound, not proof
   that the same target is exactly attainable at both wavelengths.
5. Probe real offsets on both sides of the midpoint peak and path bottleneck.
   The global signed offset grid includes these new samples. Replay tracking on
   each new row, reusing raw packets. Refine until both capacity and midpoint
   common-peak changes are within the existing grid tolerance, or the explicit
   capacity/sample limits are reached. Missing intervals are not interpolated
   across. This is a scoped stability check, not a global-maximum certificate.
6. Freeze K after capacity selection. Fit offsets by the existing shared-geometry
   broadband minimax path and construct the PCHIP geometry. Continue direct FDE
   checks of selected anchors and independent z midpoints. Later table/z
   refinement rechecks capacity but does not silently lower the frozen amplitude.
   Exact PCHIP slope/curvature checks still apply.

The objective is
`max(abs(Re(delta)-delta_target)/D, abs(complex(kappa)-kappa_target)/K)`.
Coupling table/z checks, downstream characterization and diagnostics use the same
saved K normalization. Their configured tolerances are unchanged. No new
target-fit acceptance threshold is invented; a stable interpolation grid is not
evidence of a small fit residual.

## Budgets, warnings and provenance

`--target-policy`, `--requested-kappa-over-delta`, and
`--capacity-max-refinements` override the corresponding optimizer fields for
`block2`/`validate-block2`. Capacity refinement defaults to two rounds and shares
the existing per-axis `sweep_samples_max` cap. Global solve/time budgets apply to
all work. Capacity construction is mandatory; completion planning may defer
later optional profile refinement while reserving final checks and exports.

Example (not a completion-time guarantee):

```powershell
python tools/run_vlac.py block2 --config config/native_sweep.json --endpoint-dir outputs/endpoint --out outputs/capacity_profile --max-solves 2000 --max-seconds 28800
```

If K is below the request, emit a warning and continue. Reports retain requested
and used amplitudes/ratios, raw complex sweep tables, peak refinement history,
capacity witness path, frozen-target recheck, both adjusted/original target
objectives, and the original-ratio shortfall. A shortfall or unverified capacity
stability yields a review result. Solver errors, endpoint incompatibility and
invalid optical extractions are not converted to an acceptance warning.

Capacity-target handoffs use schema 5 and carry their direct selection evidence
and complete target specification. Loading recomputes capacity from the saved
table and verifies target arrays and the objective. Historical fixed-ratio writes
retain schema 4; compatible schemas 1/2/4 remain readable under their original
policy. Schema 3 stays unsupported. Relabeling a capacity target as schema 4 is
rejected. Target policy/ratio are part of Block 2+ compatibility; Block 1 physics
identity is unchanged, so this policy alone does not require rerunning Block 1.
Workflow checkpoints distinguish policies, while unchanged raw FDE packet keys
remain reusable. Legacy standalone LSF does not implement this policy.

## Physical interpretation

A smaller K changes the original design. In the approximately real lossless
two-mode model the modal separation is `sqrt(delta^2+4*kappa^2)`; the ideal
midpoint separation is 2K instead of D. The original Blackman parameter is no
longer exactly the eigenmode mixing angle. A good rescaled coefficient fit does
not establish adiabatic transfer at the original length. Reports include a
sampled real-model gap/derivative diagnostic with no pass threshold. Both-state,
required-launch propagation, interior-wavelength assessment and appropriate
independent model checks remain separate performance work.

REF-002 equations (3)-(7) supply the original cosine/sine targets and ratio 0.5;
REF-004 supplies the vertical width/separation design context. Capacity selection
and target scaling are this project's named alternative, not a method or
performance guarantee attributed to those papers. Current transverse convergence
limitations are retained. Offline tests use labeled synthetic optical fixtures.

## Initial implementation verification (2026-11-30)

The full 256-test offline suite passed, followed by 58 focused tests after the
final characterization-normalization change. A replay of the saved real MODE
five-width, 17-offset, two-band-edge table selected K=4586.061222653364 rad/m,
versus the requested 26055.742945728358 rad/m. Six fresh production-mesh FDE
calls repeated the midpoint coefficients at 1260/1340 nm with zero recorded
complex-coupling difference from the saved values. The diagnostic retained an
eight-call total cap and original 660-second deadline across a retry-reserve
stop (five completed calls, then one additional call using cached packets).
Local evidence is in
`diagnostics/feasible_kappa_validation_20261130_run02/report.json` in the original
workspace. This verifies real-data calculation and coefficient repeatability;
it is not a completed optimization under the new target, a transverse convergence
certificate, a runtime speedup measurement or physical-device validation.
