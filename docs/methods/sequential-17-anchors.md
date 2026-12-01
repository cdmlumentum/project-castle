# Separate detuning and coupling stages on 17 geometry anchors (v0.28.0)

Version 0.31.0 standard configs explicitly select
[adaptive_permitted_offsets_v1](adaptive-kappa.md) for the offset lookup.
The full-row construction described below remains reproducible as
optimizer.coupling_sampling=full_offset_rows_v1 and is the omitted-field
default for historical configurations. Both policies retain all 17/33 checks.

`sequential_17_anchor_v1` is the default in `config/default.json` and
`config/native.json`, and is explicit in `config/native_sequential_17.json`.
`config/native_sweep.json` retains `sweep_anchored_v1` for historical comparisons.
Omitted fields in saved/custom configurations retain their previous semantics.

Version 0.30.0 standard configs additionally select [positive-root coupling and
midpoint-signed offsets](positive-root-signed-offsets.md), consistently in capacity,
fitting and handoff checks. The 17/33 construction and tracking gates stay intact.

This method constructs exactly 17 uniformly spaced geometry knots, including
both fixed endpoints and z=L/2. For L=1.5 mm the spacing is 93.75 um. Width and
signed lateral offset are interpolated separately with shape-preserving PCHIP
cubics. These curves have continuous first derivatives; second derivatives can
jump at knots. Configured slope/curvature constraints remain enforced. The
vertical gap, lower width, materials and transverse solver settings are fixed.

## Independent stages

1. **Width.** Sweep isolated upper-guide width on the full production domain at
   the configured design wavelength(s). Select an ordered 17-width path using only
   `max(abs(Re(delta_beta)-delta_target)/D)`, with exact optimized endpoints.
   Direct isolated solves at the selected widths check optical-table interpolation.
   Refine the lookup table by `2*N-1`, within its explicit sample/refinement caps.
   Freeze all 17 values and their PCHIP width curve, recording a geometry hash.
   A finite-grid cap can leave table convergence needing review; it does not
   establish an exact target fit. This stage never calls a coupling objective.
2. **Capacity.** On the frozen widths, run the existing midpoint-first tracked
   offset sweeps and [capacity policy](feasible-kappa.md). Freeze
   `K=min(requested K,sampled capacity)`; retain D. Warn and continue when the
   requested ratio is unmet. Raw complex optical coefficients are never rescaled.
3. **Coupling.** At each frozen width, use its own signed-offset sweep and select
   an ordered 17-offset path using only
   `max(abs(complex(kappa)-K*sin(theta))/K)`. There is no joint width/offset search.
   Direct anchor checks validate the lookup predictions; only the offset tables
   and offset values may change during this stage. Recheck the frozen K against
   the final sampled capacity. Compare actual coupled-domain detuning with the
   direct isolated-width results. A change exceeding the existing normalized
   grid tolerance is a review flag, never permission to refit the widths.
4. **Independent longitudinal checks.** Evaluate the same continuous geometry
   directly at all 17 anchors and all 16 intervening midpoints. Compare complex
   delta/kappa with PCHIP interpolation of the coarser coefficient grid, using
   D and the saved K as normalizations. If needed, refine only the coefficient
   sampling grid to 65, then 129 locations. Both geometry curves stay unchanged.
   Publish the denser directly calculated coefficients and recompute BOTH fit
   objectives on that grid. Thus between-anchor target errors cannot be hidden
   by an anchor-only objective. More coefficient samples do not repair a poor
   geometry fit; a geometry needing more than 17 knots remains a design limitation.

`J=max(J_delta,J_kappa)` is retained only as a backward-compatible report metric
on the published direct grid. It does not select either geometry stage. Reports
separate isolated width-stage fitting, coupling-stage anchor fitting, final
direct-grid fitting, table interpolation, post-offset detuning changes, capacity
stability and longitudinal interpolation. No target-fit pass threshold is invented.

## Configuration, budgets and recovery

The named method requires `device.z_samples_initial=17` and
`device.z_samples_max>=33`; these are not five-anchor warm starts. The new default
maximum is 129. `optimizer.max_grid_refinements` applies separately to the width
lookup, offset lookup and fixed-geometry coefficient checks. Initial lookup grids
still use `sweep_width_samples=17`, `sweep_offset_samples=17`, and a per-axis cap
of 65. These sample counts are independent of the 17 geometry knots. Capacity
probing can add offset samples within the same cap.

The CLI records a sample-slot work estimate before creating the backend. These
slots include cache hits and duplicate geometries and are not fresh FDE calls or
a runtime guarantee. Moving from five to 17 distinct widths multiplies the initial
conditional offset-table slots by 3.4 before reuse, recovery and refinement.

The initial 17-knot construction and its 33-location direct check are mandatory.
Hard time/solve exhaustion propagates as **incomplete** with preserved attempts
and caches; it cannot publish a five-knot substitute. A soft completion plan can
defer additional offset-table/coefficient refinement after mandatory work,
yielding a completed **review** result with explicit reasons. Width-table checks
finish or reach their explicit numerical caps before the width curve is frozen.

Checkpoints distinguish this method from historical sweeps and save the frozen
width stage, completed tracked rows and full profile grids. Recovery after a
coupling interruption reuses the width stage without re-optimizing it. Native
raw optical keys remain unchanged. Stage hashes, mandatory coordinates, direct
capacity evidence and final separate objectives are checked on handoff loading.
Schema 5 remains the capacity-target handoff; method compatibility prevents
relabeling an old five-anchor result as the new workflow. Block 1 physics identity
is unchanged, so the method alone does not require new endpoint optimization.

```powershell
python tools/run_vlac.py block2 --config config/native_sequential_17.json --endpoint-dir outputs/endpoint --out outputs/sequential17 --max-seconds 14400 --max-solves 12000
```

The command is an example budget, not a completion guarantee. Historical endpoint
handoffs must still match the physical settings. Trial-only acceptance overrides,
such as the previously accepted domain-neff tolerance, are explicit run settings;
this method does not change repository tolerance defaults.

## Validation boundary

The standard configs now select [single-wavelength design at 1310 nm](single-wavelength.md).
Explicit historical band configs retain both band edges. Numerical convergence requires the lookup checks, the post-offset
detuning check and fixed-geometry longitudinal interpolation checks to pass their
existing tolerances. A broadband target can remain unreachable even with a
converged numerical representation. Capacity shortfall/stability and extraction
quality independently affect the review status.

Blocks 3/4 and characterization reconstruct the same 17-knot geometry even when
the coefficient grid is denser. Local FDE, smooth geometry and a small coefficient
fit do not establish adiabatic transfer, transverse convergence, interior-band
accuracy or physical device performance. Those remain separate studies.

The original sequential width/detuning and separation/coupling rationale is
REF-002/004 in the [source register](../references/source-register.md). The fixed
17-knot stages, finite-grid path, capacity policy and checks are named project
alternatives. Offline fixtures are labeled synthetic; they are numerical contract
tests, not physical validation.
