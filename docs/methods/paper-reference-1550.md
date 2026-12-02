# Single-point paper-reference stack

`config/paper_vertical_1550.json` opts into `paper_vertical_1550_v1`. Existing
configs retain `oxide_halfspace_v23` and their historical handoff signatures.
This implements suggestion 1 of the replication plan only; it does not add a
coupling-aware search or run profile optimization.

At the single supported design wavelength, 1550 nm, the paper gives n=1.90
for PECVD SiN, n=1.47 for the interlayer oxide and n=1.44 for bottom oxide.
The liquid anchors are 1.55 (cross) and 1.37 (bar), referenced to 25 C.
The substrate uses n=3.4763795526495227, k=0, read using `getindex` from the
installed MODE v221 `Si (Silicon) - Palik` database on 2026-12-02. The paper
does not provide a substrate-index model. This is an explicit room-temperature
substrate assumption, not a supplied doping or thermo-optic model.

These constants are carried on the configured 1540-1560 nm numerical material
fit interval. This interval does not establish physical dispersion validity:
configuration validation restricts the profile to the single 1550 nm design
point and fixed reference temperature. Broadband or temperature studies require
a separately named model with supporting data. No Green-table extrapolation or
silent shift of the Luke SiN model is used.

The stack has silicon below y=-3 um, bottom oxide from -3 um to 0, spacer
oxide from y=0 to the lower face of the upper SiN layer (1.35 um), and liquid
above that face. SiN slabs/ridges overlay these hosts. Thus the oxide gap
between the lower ridge top and upper-layer bottom is 1.0 um. The 350 nm SiN
thickness, 175 nm residual slabs, 2 um lower ridge, full lateral slabs,
separate lower modes by liquid state and numerical/tracking gates are retained.
Both Python and native LSF install these distinct material regions.

The bottom PML now lies in silicon, not oxide. The existing 0.5 um bottom
margin, 528x208 mesh, 26 um lateral domain and eight trial modes are retained;
this implementation does not certify their convergence. Both backends search
near the SiN guide spectrum instead of the maximum substrate index.
For isolated upper guides, the initial guess varies linearly with width from
1.60 to 1.65 in cross and 1.55 to 1.60 in bar over 0.9-1.6 um (clamped outside
that range). Other cases start at 1.60. These are eigensolver seeds, not an
effective-index model or a change to modal selection. An unchanged-geometry
diagnostic at the 0.9 um cross endpoint found
the TE guide mode at neff=1.610378955 with this initial guess; searches near
1.9 and 1.7 had returned no modes. Normal polarization/core/overlap selection
remains active. The isolated bar-state upper guide uses n=1.55: its 0.9 um
endpoint diagnostic found neff=1.564446425 and core fraction 0.433. The n=1.6
search returned no modes there; a lower n=1.5 search selected a slab-like
candidate with core fraction only 0.00156, not the intended ridge mode.
An empty eigensolve alone is not evidence of physical cutoff.
At 1.6 um, direct diagnostics found the ridge modes at neff=1.634711213 (cross,
core fraction 0.585) and 1.597134675 (bar, core fraction 0.643). A fixed 1.60
cross-state search instead selected a weakly confined candidate (core fraction
0.0692); it is not used for the endpoint illustration. Intermediate-width,
coupled-mode and transverse-convergence validation remain separate work.

For a fixed-width endpoint illustration, without a search:

```powershell
python tools/run_vlac.py endpoint-betas --config config/paper_vertical_1550.json --input-width-um 0.9 --output-width-um 1.6 --out outputs/paper1550_fixed_endpoints --max-solves 48 --max-seconds 1800
```

The diagnostic uses full-domain isolated modes at -5/+5 um offsets. It saves
`endpoint_betas_linear.png/.pdf`, the numeric CSV, selected complex fields,
installed-index readbacks, a final isolated-mode LMS project, configuration,
run status and `fixed_endpoint_betas_result.json`. Lines are illustrative linear
connections between endpoint calculations over 900 um, not a simulated taper.
Sign/balance diagnostics are reported even when the chosen widths fail them.
No `block1_result.json` is published or usable optimized handoff implied.
The additional `input_upper_mode_profiles.png/.pdf` shows the specified input
width in both liquid states, with full-domain and close-up views. Its cyan
outlines mark SiN; the dashed white line marks the bottom-oxide/silicon interface.

Licensed endpoint diagnostic on 2026-12-02 completed eight guide/state/end
cases in 110.23 s with seven fresh charged calls (one preflight and six unique
isolated sections; identical lower endpoint sections reused in memory). Including
preserved unsuccessful attempts and search diagnostics, 26 of 48 calls were used.
The four native upper indices match the separate Python diagnostic indices to
better than 1e-12; material readbacks match all four specified solid indices.
The 0.9 um modes have transverse-electric fractions 0.999129/0.997812 and core
intensity fractions 0.400201/0.432769 (cross/bar). These are resampled transverse
E-field metrics, not power confinement or a mesh-convergence certificate.
Cross detunings are -34961.449 and +63673.442 rad/m. Sign reversal passes, but
the existing endpoint magnitude-balance check fails (58.2% mismatch versus 10%
tolerance). The fixed widths are therefore diagnostic, not optimized endpoints.

Sources: D'heer et al., *Vertical liquid controlled adiabatic waveguide coupler*,
Optics Express 26, 19877-19884 (2018), sections 2-4, figures 1 and 4,
https://doi.org/10.1364/OE.26.019877; installed MODE v221 material database;
Ansys `getindex` documentation, https://optics.ansys.com/hc/en-us/articles/360034409674-getindex-Script-command.
