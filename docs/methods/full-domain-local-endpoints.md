# User-selected local-mesh Block 1

`full_domain_local_mesh_v1` directly solves both isolated guides at each actual
endpoint offset, sampled upper width, liquid state and design wavelength. It
does not share a precomputed lower mode between geometry-dependent local grids.
Both retained slabs, physical stack, fixed offsets, tracking/mode gates, signed
detuning, raw complex coupling convention and endpoint balance checks remain.

The user selects `solver.local_mesh_policy=common_core_gap_v1`, independent
`local_dx_m`/`local_dy_m` and `local_mesh_padding_m`. Both core regions remain
present when either optical ridge is disabled. A full-width y override covers
both SiN layers and the gap. Nominal background remains 528x208. Native actual
grid equality and requested local step coverage are checked before coefficient
subtraction. Cache/handoff identities include the complete local settings.

This is user-selected resolution, not a fabricated Block 0 certificate or a
passed convergence study. Exported numerical status remains review. Existing
offline/shared-centered endpoint methods reject this configuration to prevent
incompatible lower-mode reuse. Historical configurations with no local policy
retain their original behavior.

The direct maximin search starts with the configured nine widths, evaluates
only directly solved pairs, and refines brackets/inverse-PCHIP proposals up to
33 widths, 5 nm width brackets and 1% objective stability. Interpolation is only
a proposal mechanism; invalid samples split branches. Every candidate pair must
retain width order, negative cross input, positive cross output, and configured
cross magnitude balance. Both cross and bar detunings enter the objective.
This bounded alternative does not claim a global optimum or target kappa/D.

The selected pair receives eight fresh isolated solves at one wavelength,
saved complex mode profiles, and the existing strict compact/full and native
coefficient endpoint preflight. Endpoint beta lines are illustrations between
the independently solved endpoints, not an interior or Block 2 simulation.
All old outputs and optical caches remain separate.
