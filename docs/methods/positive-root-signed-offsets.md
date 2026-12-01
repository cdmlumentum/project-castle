# Positive coupling root and midpoint-signed offset policies

Version 0.30.0 explicitly selects these policies in `default.json`, `native.json`
and `native_sequential_17.json`. They address the November 30 / December 1,
2026 Block 2 rejection at 1310 nm. They are numerical-method alternatives;
historical configs and handoffs are not relabeled.

## Extraction

`solver.coupling_branch_policy=principal_positive_root_v1` uses

```
kappa_squared = ((beta_plus-beta_minus)/2)^2 - ((beta_upper-beta_lower)/2)^2
kappa = principal_complex_sqrt(kappa_squared)
```

The real part is nonnegative. On the imaginary axis the imaginary part is
nonnegative. Thus a real nonnegative square always yields its positive root;
complex values retain their imaginary component. There is no absolute value,
negative-square clipping or optical rescaling. Previous kappa cannot reverse the
root under this policy. Existing negative-square extraction flags are unchanged.
Python, guarded native selection, configured native extraction, and the direct
LSF `vlac_extract` entry point implement the same rule. The explicit
`continued_complex_v1` policy preserves historical nearest-previous-root behavior.
Omitted saved/custom configuration fields select that historical policy.

## Geometry

`optimizer.offset_policy=midpoint_signed_offset_v1` requires negative input and
positive output offsets and an anchored sweep method. The signed center-to-center
offset obeys

```
d(z) < 0       for 0 <= z < L/2
d(L/2) = 0
d(z) > 0       for L/2 < z <= L
```

Endpoint offsets are fixed by the configuration (-5/+5 um in the standard
1310 nm configs since v0.31.1; -8/+8 um in the original v0.30.0 trial).
The 17 uniform geometry anchors, frozen width stage and PCHIP geometry remain.
The midpoint is an exact zero anchor. No left/right mirror
symmetry is imposed. Monotone PCHIP plus strictly signed anchors establishes the
signs over the continuous intervals, without clipping a fitted curve afterward.

The same admissibility mask is applied to capacity paths, coupling-only offset
selection, frozen-target capacity rechecks and handoff validation. A forbidden
sample remains in the raw optical table but cannot select geometry or establish
capacity. An empty permitted path is a numerical rejection. The alternative
`unrestricted_v1` retains the historical signed-axis search without half constraints.

## Tracking, budgets and evidence

The 0.55 tracking threshold and bounded midpoint continuation are unchanged.
Recovery inserts directly solved intermediate cross sections from the last
accepted reference, never advances a rejected reference, and never translates
the coupled field as one rigid object. The new sign restriction does not itself
bound slope or prove mode identity. The existing slope/curvature controls remain
available. Mandatory 17-anchor / 33-location checks and optional fixed-geometry
65/129 coefficient checks remain independent of recovery points.

The old trial's retained-table replay changes sampled capacity from 0.000129642
to 6032.126646 rad/m and reduces the first offset step from 14.6957 to 4.17391 um.
At the previous failure location, z=11.71875 um, the predicted displacement from
the input falls from 2.74108 to 0.711483 um. These are offline construction
diagnostics, not fresh coefficients or proof of convergence. Capacity on the last
two retained grids still changes by 3.47%, above 1%; K/D is about 0.11134 rather
than the requested 0.5. A new run must measure/refine capacity again.

Block 1's isolated endpoint identity is unaffected. Block 2+ signatures include
the two policies, and capacity evidence records them explicitly. Checkpoint and
derived-grid identities invalidate older coupling/capacity/profile results.
Never resume the old frozen K or reinterpret its rows as a new-policy checkpoint.
Exact-key raw FDE packets can be shared when only configured extraction/offset
policies change: those settings do not alter the raw optical problem. Source
implementation hashes remain conservative, so older-release raw cache keys are
not automatically migrated or relabeled. Preserved width evidence may only be
imported after a separate compatibility check; normal checkpoint resume requires
the exact current identity.

Use `python tools/run_tests.py test_positive_signed_policies` for labeled synthetic
regressions and `python tools/validate_native_mode.py --math-only` for installed
MODE arithmetic parity. Licensed reports belong in `diagnostics/` and production
runs require a new output directory and explicit budgets. Neither these checks
nor successful tracking establishes transverse convergence or device performance.

## Scoped verification on December 1, 2026

Installed MODE v221 passed 16 arithmetic parity checks (including both root
policies) and six explicitly synthetic native control-flow/import checks. These
used no FDE solves. A separate real input-segment check used nine fresh FDE calls
in 220.75 seconds, with a 16-call / 600-second budget, the original 528x208 optical
mesh and retained real input-reference fields. At the previous failure coordinate,
the revised geometry's similarity was 0.818634 rather than 0.505572. The direct
jump to the first anchor still failed; existing depth-three midpoint recovery
then reached it with accepted scores 0.605025, 0.643200 and 0.575624. The 0.55 gate
was not relaxed. This confirms the need to retain bounded continuation even with
the sign constraint. Full Block 2 fitting, capacity refinement, the 33-location
check, transverse convergence and physical-device validation were not performed
by that input-segment check.
