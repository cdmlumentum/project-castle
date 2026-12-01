# Endpoint settings (v0.31.1)

On December 1, 2026 the user requested fixed lateral input/output offsets of
**-5/+5 µm** and an effective-index consistency tolerance of **5e-4**.
`config/default.json`, `config/native.json` and `config/native_sequential_17.json`
now explicitly select:

```json
{
  "geometry": {
    "d_c2c_input_m": -5e-6,
    "d_c2c_output_m": 5e-6
  },
  "solver": {
    "domain_convergence_neff_tolerance": 5e-4
  }
}
```

The wider `d_c2c_bounds_m=[-8e-6,8e-6]` bounds remain, preserving the 26 µm
full FDE domain. The optical mesh stays 528×208 and
`mesh_convergence_neff_tolerance` stays 2e-5. The Block 0 convergence target,
coefficient tolerances, negative-κ² rejection, positive complex root, field
tracking gates and midpoint-signed offset policy are unchanged.

The consistency allowance is 2.5 times the preceding user-accepted trial value
of 2e-4 (25 times the former checked-in 2e-5 value). This is an explicit
accuracy tradeoff, not evidence of improved optical accuracy. It does not
resolve negative-κ² extraction flags or establish mesh convergence.
No new licensed simulation is implied by this configuration update.

Geometry enters Block 1 and downstream handoff signatures. Recompute or
independently reverify a matching Block 1 handoff before running Block 2 with
these settings; do not relabel previous ±8 µm artifacts or checkpoints.
Historical saved/custom configs and legacy band presets retain their explicit
values or historical omitted-field defaults. Prior trial outputs remain unchanged.
