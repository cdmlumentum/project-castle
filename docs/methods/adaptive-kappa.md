# Adaptive permitted-offset coupling lookup (v0.31.0)

Standard configs retain sequential_17_anchor_v1 and explicitly select
optimizer.coupling_sampling=adaptive_permitted_offsets_v1. This is a named
alternative to full_offset_rows_v1, which remains the meaning of an omitted
field. Historical saved configurations retain their original method.

The isolated detuning-only width stage, 17 frozen PCHIP geometry knots, fixed
optimized endpoints, retained-slab reference, native FDE settings, supermode
selection, upper-minus-lower detuning and complex coupling root are unchanged.
Both isolated upper modes and coupled modes are still directly solved at each
new requested geometry. The invariant lower packet remains cached separately
for every wavelength and actual liquid index.

## Sampling and fitting

1. After freezing widths, solve the midpoint at exactly zero offset first.
   The endpoint rows contain only their exact configured offsets (-5/+5 um
   in the standard 1310 nm configs since v0.31.1). Before the
   midpoint, sample only negative offsets; afterward, only positive offsets.
   No forbidden offset is solved as a lookup or tracking bridge.
2. Seed each other permitted half-interval with five directly solved points,
   controlled by adaptive_offset_initial_samples. The signed intervals are
   open at zero. Their nearest-zero sample is one finest configured candidate
   spacing from zero: total offset span divided by
   (sweep_samples_max-1)*sweep_interpolation_subdivisions. At standard settings
   this is 19.53125 nm for -5/+5 um endpoints (31.25 nm for -8/+8 um);
   very narrow asymmetric intervals clamp it inside their
   own seed spacing. Ordinary seeds reuse exact historical lattice coordinates
   where possible. This resolution is explicit sampling policy, not a
   fabricated infinitesimal sign or a claim that zero is permitted off-midpoint.
3. Refine direct brackets around each row's sampled positive-real peak within
   the existing capacity refinement budget and row sample cap. Capacity uses
   only directly sampled valid coefficients, the common same-offset supply
   across wavelengths, and the existing ordered endpoint-connected path.
   Freeze K only after this stage. Imaginary coupling retains its existing
   eligibility tolerance and remains present in every fit residual.
4. Invert each valid complex-linear lookup interval using bounded secant
   predictions, augmenting the configured candidate grid. Select the global
   ordered path with the existing full-complex minimax coupling objective.
   An independent row root cannot override ordering or fabrication constraints.
5. Evaluate the selected anchors and all 16 longitudinal midpoints directly.
   If lookup predictions miss the existing 1% normalized table tolerance,
   insert selected target offsets and bracket midpoints, replay tracking, and
   refit within the existing refinement/sample/completion budgets. Only the
   offset curve changes. Optional 65/129-location coefficient checks retain the
   frozen geometry and their existing tolerances.

Rows have independent coordinates. A rectangular export uses a union of these
coordinates plus a direct-sample mask. An unrequested coordinate is not an
optical sample. A requested but rejected coordinate splits interpolation and
tracking; it cannot be bridged by ignoring its missing value. The exported
coefficients on the final longitudinal grid are direct FDE data.

The cap sweep_samples_max applies per adaptive row; the union can be larger.
Five-point seeding gives 14*5+3 = 73 initial lookup slots per wavelength, versus
17*17 = 289 historical full-row slots. These are not fresh FDE counts: capacity
probes, selected targets, longitudinal checks and tracking recovery add work;
repeated widths and exact raw cache hits remove work. No measured licensed
runtime speedup is claimed.

## Compatibility and execution

Sampling policy and controls enter Block 2+ compatibility signatures. Sparse
direct masks, coordinates, predictions and capacity witnesses are validated
when loading the existing versioned handoff. A historical full-row handoff
cannot be relabeled as adaptive. The sampling algorithm alone does not change
Block 1 physics identity; the v0.31.1 endpoint setting change does.
Workflow checkpoints receive a new identity; unchanged native raw FDE keys
remain reusable. Completed sparse rows and profile grids are checkpointed.
Refinement rounds commit atomically so interruption cannot silently grant
extra rounds; individually completed native raw packets still persist.

Use the repository launchers:

    python tools/run_vlac.py block2 --config config/native.json --endpoint-dir <endpoint> --out <new-output> --max-solves 12000 --max-seconds 14400
    python tools/run_vlac.py block2 --config <historical-full-row-config> --coupling-sampling full_offset_rows_v1 --endpoint-dir <endpoint> --out <other-output>
    python tools/run_tests.py

Hard exhaustion before the mandatory 17/33 work completes remains incomplete.
Optional refinement deferral, sample limits or failed checks remain review.
Finite sampled peak stability does not establish a global capacity maximum,
an exact target fit, transverse convergence or physical device performance.
Nonmonotone optical branches and narrow unsampled features remain reasons for
independent optical checks. The standalone LSF fitting alternatives do not
implement this package sampling policy.

## Upper-mode translation was assessed and rejected

A read-only replay of the earlier licensed 1310 nm, 528x208 mesh table compared
centered and actual-offset isolated upper modes while holding the actual lower
mode and coupled eigenvalues fixed. It reconstructed the original source/cache
identities, checked packet checksums, and did not relabel or migrate old data.
Of 72 nonzero-offset comparisons over 12 distinct widths, 68 exceeded the
existing 2 rad/m + 1%*abs(kappa) coefficient criterion. The largest complex
kappa discrepancy was about 6631.55 rad/m. High translated field overlap did
not imply sufficiently accurate eigenvalue differences.

Local evidence in the original workspace:
diagnostics/adaptive_kappa_implementation_20261201/upper_translation_cached_audit.json.
Baseline source commit: 69ab1a26689403b0d254fd383e4f974aaeed97c2.
The replay used 84 complete cached comparisons including 12 zero-offset controls,
with zero fresh FDE calls. Direct isolated upper solves therefore remain enabled.
This comparison does not establish mesh convergence or physical validation.

REF-002 equations (5)-(7) motivate the existing splitting extraction; REF-004
provides the vertical device context. Adaptive sampling and permitted-row pruning
are project algorithms, not procedures attributed to those papers. Ansys overlap
tracking guidance supports retaining small-step recovery and field identity gates.
