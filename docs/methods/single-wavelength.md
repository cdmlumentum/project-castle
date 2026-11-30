# Single design wavelength (v0.29.0)

The standard `default.json`, `native.json` and `native_sequential_17.json`
configurations select `device.wavelength_policy=single_wavelength_v1` and
`device.target_wavelength_m=1.31e-6` (1310 nm). A new `WorkflowConfig()` also
selects 1310 nm. `--wavelength-nm 1320`, for example, explicitly selects a different
single design wavelength. The same policy controls Blocks 0 through 4, solver
preflight, endpoint verification, capacity selection and longitudinal checks.

This is a named spectral alternative. It does not change the retained-slab
geometry, mesh, materials, mode tracking, upper-minus-lower detuning, complex
coupling extraction, target policy or acceptance tolerances.

## Design stages

1. Block 0, if requested, checks its transverse settings at the design wavelength.
   Its certificate identity includes the single-wavelength policy and target.
   A historical band certificate is not silently reused for a new wavelength.
2. Block 1 searches endpoint widths using both liquid states at the design
   wavelength. Cross-state input detuning remains negative, output positive;
   width ordering and magnitude balance still apply. The original definition
   of D, the minimum endpoint detuning magnitude over both ends and states,
   remains unchanged. There are four endpoint records rather than eight. Fresh
   verification and separate lower modes by state are retained where configured.
3. Block 2 keeps the [17-anchor stages](sequential-17-anchors.md). It selects
   widths from isolated detuning only, freezes the entire PCHIP width curve,
   measures sampled coupling capacity on those widths, then selects offsets
   from the full complex coupling objective. The capacity policy freezes
   K=min(requested K,capacity) and warns on a requested-ratio shortfall. D and
   raw optical coefficients are not rescaled. There is one wavelength per row.
4. The mandatory 17 anchors plus 16 longitudinal midpoints remain: at least
   33 direct locations at the single wavelength. Additional z sampling keeps
   the 17-knot geometry fixed. Width/offset table errors, target residuals,
   post-offset detuning changes, capacity stability and z errors remain distinct.
5. Block 3 evaluates the saved geometry in the bar state at the design wavelength,
   with independent z checks. Optional retained characterization checks both
   states, also at that one wavelength by default.
6. Block 4 propagates the retained cross/bar coefficients for both input launches.
   The default output has four state/launch cases, each at 1310 nm. RK4 convergence,
   power checks and the physical-validation boundary are unchanged.

Wavelength interpolation is **not applicable** to a singleton wavelength axis;
it is not recorded as a passed bandwidth check. Coefficient arrays retain their
wavelength dimension, shape `(1,n_z)`. A one-wavelength dataset cannot be
interpolated or broadcast to predict another wavelength.

## Material support and optional assessment

In single-wavelength mode, `wavelength_min_m`/`wavelength_max_m` specify material
table support, not optimization constraints. Their default 1260--1340 nm interval
and material sampling remain intact; the target must lie within that interval.
To select a design wavelength outside it, explicitly extend material support
and provide material data valid there. Setting min=max is not the API for a
single-wavelength design. Sampled materials and their fitted support remain
separate from the number of requested FDE design wavelengths. See the
[Ansys material settings](https://optics.ansys.com/hc/en-us/articles/360034916973-FDE-solver-Simulation-object).

Bandwidth assessment is opt-in and never refits geometry or changes D/K:

```powershell
python tools/run_vlac.py characterize --profile-dir outputs/profile_1310 --out outputs/assessment_1310 --assessment-wavelengths-nm 1260 1310 1340 --max-seconds 3600 --max-solves 2000
```

The explicit SI equivalent is `characterization.wavelengths_m`. Its independent
spectral sample cap is `characterization.wavelength_samples_max` (33). Nested
assessment can refine z and wavelength; it retains the actual calculated grid.
Guarded tracking independently checks compact/full isolated endpoint modes for
new assessment wavelengths before using them as consistency baselines. These
are fixed-geometry assessment records, not newly optimized endpoints. A saved
assessment records its original request, so downstream propagation can consume
it without repeating the CLI request or changing the single design wavelength.

## Compatibility and budgets

Historical explicit configurations select `band_edges_v1`; saved/custom files that
omit both new spectral fields retain that historical policy, including compact
configs without a device section.
Band-mode handoff schemas 1/2/4/5 keep their existing meanings. New single-design
handoffs use schema 6, validate the exact wavelength and require four matching
state/end cases. Relabeling historical results as single-wavelength data is
rejected. Re-optimize Block 1 before a production single-wavelength Block 2;
old widths may inform a search, but old D and band-edge records are not the new
handoff. Workflow checkpoints are separate. Only identical raw optical cache
keys may be reused; an old band-edge packet cannot substitute for 1310 nm.

The standalone LSF alternative also accepts one design wavelength in its
existing supported legacy-reference/coordinate-pattern scope. It still rejects
guarded tracking, retained-slab references and 17-anchor methods; those use the
package block commands with the native backend. Native loops and MAT import
preserve the singleton wavelength axis and configured lower-state coverage.

For an unchanged sampling path, initial offset-table slots fall from 578 to
289, and the 33-location direct check from 66 to 33. These are coefficient
evaluations, not counts of fresh eigensolves. Cache state, retries, refinements,
field transfer and setup overhead determine actual runtime. A first 1310 nm run
will usually need fresh optical data. No two-hour completion guarantee follows.

Single-wavelength fitting removes the competition between two spectral targets.
It does not establish feasibility of the requested K/D, z/mesh/domain convergence,
bandwidth or physical adiabatic transfer. Real optical verification and explicitly
labeled synthetic implementation tests are reported separately.
