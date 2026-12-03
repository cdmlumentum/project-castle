# Focused common core/gap mesh study

`common_core_gap_v1` is an explicit alternative to `active_ridges_v1` local
overrides. It preserves the physical model, full domain, complex splitting
convention and acceptance tolerances. Both core overrides remain present when
either optical ridge is disabled. A separate y-only override spans the full
lateral domain and both SiN layers, the intervening gap, and a tested buffer.
The minimum-step constraint is set below the smallest requested local step.
Both Python and native geometry builders implement this plan.

The native sampler exports actual x/y field coordinates. The focused study
rejects differing isolated/coupled grids and ignored local step constraints.
Common-mesh raw cache keys retain disabled-ridge width/offset dependencies,
because those still affect the numerical grid. Profile values and implementation
hashes are part of the optical identity. No historical cache/checkpoint is
relabelled or used as compatible evidence for this alternative.

Run with `python tools/run_vlac.py local-mesh-study --config CONFIG --out OUTPUT`
using a fresh full-domain configuration and explicit wall/solve budgets.
The study measures a fresh uniform baseline, then 20/10 nm core-x/stack-y steps,
independent 10/10 and 20/5 nm tests, combined 10/5 and 5/2.5 nm tests. Failure of
the final combined comparison stops the study. Passing settings proceed to
0.6/0.8 um buffers, independent and combined background refinements, independent
x/top/bottom padding at 1.25/1.5, a PML guard, both-state/intermediate-offset
checks, direct width/offset perturbations, and fresh timing repeats. Every
sample is an uncached three-FDE native optical extraction. Native failures are
charged their full reserved maximum when partial counts are unavailable.

The existing complex coefficients, phase error, effective index, polarization,
loss, field/subspace overlap and interpolation-alias gates apply. Cross triplets
also require absolute ratio change below 0.00025. No tolerances are relaxed.
The original candidate widths and aligned seed remain fixed for comparison;
their ratios are not reoptimized attainable ratios or global kappa maxima.

A scoped pass is not a full-envelope Block 0 certificate, production endpoint
handoff, endpoint optimization, or physical validation. Old uniform samples
are comparison evidence, not a converged reference. Actual selected endpoint
widths and a re-found phase match need further checks before a production run.
Record actual cell counts, elapsed time, and supervisor memory observations;
do not infer speedup from fine-region area. FDE is a graded Cartesian mesh.

Official sources: [Ansys FDE simulation object](https://optics.ansys.com/hc/en-us/articles/360034916973-FDE-solver-Simulation-object),
[mesh override object](https://optics.ansys.com/hc/en-us/articles/360034901833-Mesh-override-Simulation-Object),
[addmesh](https://optics.ansys.com/hc/en-us/articles/360034924253-addmesh-Script-command).
Properties must also work on the installed MODE release; licensed execution
is distinct from offline contract-test success.
