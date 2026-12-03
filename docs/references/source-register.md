# Simulation source register

## Common core/gap mesh assessment (2026-12-03)

Ansys [FDE mesh controls](https://optics.ansys.com/hc/en-us/articles/360034916973-FDE-solver-Simulation-object)
and [local overrides](https://optics.ansys.com/hc/en-us/articles/360034901833-Mesh-override-Simulation-Object)
document nonuniform Cartesian FDE meshes, independent axis overrides, the global
minimum-step constraint and actual cell counts. The common disabled-ridge mesh,
gap band, cache dependency policy and scoped acceptance sequence are named
project methods, not claims attributed to the device papers. See
[scope and validation](../methods/local-core-gap-mesh.md).

## Paper-reference single-point reconstruction (2026-12-02)

- REF-004 sections 2-4, figures 1 and 4 supply the 1550 nm film/liquid index
  anchors and physical stack for `paper_vertical_1550_v1`.
- Silicon substrate n=3.4763795526495227, k=0 at 1550 nm was read from installed
  MODE v221 `Si (Silicon) - Palik` using the documented `getindex` command.
  Its substrate index is an explicit modelling assumption, not a number
  reported by REF-004. No new material dispersion or thermal data are claimed.
- See [the method and scope](../methods/paper-reference-1550.md). The direct
  0.9/1.6 um endpoint illustration is not a fresh endpoint optimization.

## Adaptive permitted-offset lookup (2026-12-01)

- REF-002 equations (5)-(7) and REF-004 remain the optical extraction/device
  sources. Adaptive complex-secant lookup, sparse direct capacity tables and
  pruning forbidden offsets are explicitly named project algorithms, not claims
  attributed to those papers. See [method and evidence](../methods/adaptive-kappa.md).
- [Ansys mode tracking guidance](https://optics.ansys.com/hc/en-us/articles/1500006158142-How-to-track-a-specific-mode-profile-for-variable-structure-dimensions)
  supports sufficiently small-step overlap tracking. Recovery remains bounded
  and inside each permitted interval; no tracking or optical tolerance is relaxed.
- Local saved-packet comparison
  diagnostics/adaptive_kappa_implementation_20261201/upper_translation_cached_audit.json:
  84 existing licensed comparisons, zero new solves; 68/72 nonzero offsets fail
  the existing complex-kappa tolerance after centered upper-mode reuse.
  Translation of isolated eigenvalues is therefore not enabled. This is a
  numerical discrepancy check, not convergence or physical validation.

## Positive-root and signed-offset policies (2026-12-01)

- User-directed `principal_positive_root_v1` and `midpoint_signed_offset_v1` are
  named project alternatives. REF-002 equations (4)-(7) give the nonnegative
  Blackman target and squared splitting extraction; complex-root selection and
  signed-midpoint geometry are explicit implementation policies, not a new
  physical validation claim. See [method](../methods/positive-root-signed-offsets.md).
- [Ansys tracking guidance](https://optics.ansys.com/hc/en-us/articles/1500006158142-How-to-track-a-specific-mode-profile-for-variable-structure-dimensions)
  supports small-step overlap tracking. Existing 0.55 acceptance and bounded
  recovery remain; the offset-sign rule alone does not guarantee tracking.
- [SciPy PCHIP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)
  documents monotonicity preservation and no overshoot. Strictly signed monotone
  anchors with one midpoint zero establish the signs between geometry knots.

Record every reference used to make a workflow, model, data, or validation decision. Use a relative link for files in this project and a durable URL or access location for material stored elsewhere.

| ID | Source and owner | Version or date | Location | Relevance to workflow | Status |
| --- | --- | --- | --- | --- | --- |
| REF-001 | Fully Adiabatic Design of Waveguide Branches; bibliographic details pending | As supplied | [PDF](Fully_Adiabatic_Design_of_Waveguide_Branches.pdf) | Original conversation reference; technical claims await content review | pending review |
| REF-002 | H. D'heer et al., Nonvolatile Liquid Controlled Adiabatic Silicon Photonics Switch, JLT 35, 2948–2954 | 2017; design equations reviewed 2026-11-27 | [PDF](Nonvolatile_Liquid_Controlled_Adiabatic_Silicon_Photonics_Switch.pdf), [author copy](https://www.photonics.intec.ugent.be/download/pub_3983.pdf) | Section II, equations (3)–(7): width from detuning, then gap from coupling; approximate splitting extraction and mode-profile alternative. Basis for sequential_width_offset_v1, not evidence of convergence in our geometry | current |
| REF-003 | Broadband and Temperature Tolerant Silicon Nitride Liquid Controlled Waveguide Coupler; bibliographic details pending | As supplied | [PDF](Broadband_and_Temperature_Tolerant_Silicon_Nitride_Liquid_Controlled_Waveguide_Coupler.pdf) | Original conversation reference; technical claims await content review | pending review |
| REF-004 | H. D'heer et al., Vertical liquid controlled adiabatic waveguide coupler, Optics Express 26, 19877–19884 | 2018; section 2 reviewed 2026-11-27 | [PDF](oe-26-16-19877.pdf), [author copy](https://www.photonics.intec.ugent.be/download/pub_4461.pdf) | Vertical adaptation: fixed lower width, variable upper width and center-to-center separation, fixed interlayer oxide. Supports sequential design rationale; process/material values remain source-specific | current |
| REF-005 | Vertical liquid adiabatic coupler workflow; user supplied Python package | v23 / 0.23.0 | [Import manifest](../legacy/v23-import.json) | Geometry, numerical algorithms and saved block contract used as the implementation baseline | current |
| REF-006 | Endpoint propagation-constant plot; user supplied attachment | Received 2026-11-26 | `C:/Users/mos68521/Downloads/endpoint_betas_linear.pdf` | Block 1 two-panel beta-versus-position layout, signed detuning annotations and explicit linear interpolation between calculated endpoints; visual reference only, numeric values are not simulation inputs | current |
| REF-007 | Ansys Lumerical field retrieval and project persistence documentation | Accessed 2026-11-26 | [getdata command](https://optics.ansys.com/hc/en-us/articles/360034409834-getdata-Script-command), [save command](https://optics.ansys.com/hc/en-us/articles/360034410814-save-Script-command) | MODE modal field retrieval and solved project persistence; new archives retain the existing selected normalized transverse Ex/Ey representation | current |
| REF-008 | Ansys Optics: FDE solver simulation object | Accessed 2026-11-26 | [Official documentation](https://optics.ansys.com/hc/en-us/articles/360034916973-FDE-solver-Simulation-object) | Independent mesh/domain controls, PML and actual mesh considerations for Block 0 | current |
| REF-009 | Ansys Optics: Tunable CROW filter, FDE settings | Accessed 2026-11-26 | [Official example](https://optics.ansys.com/hc/en-us/articles/360051107554-Tunable-CROW-Filter) | Mesh and domain convergence guidance | current |
| REF-010 | Ansys Optics: addmesh | Accessed 2026-11-26 | [Official command](https://optics.ansys.com/hc/en-us/articles/360034924253-addmesh-Script-command) | Local override construction in the Python/native adapters | current |
| REF-011 | Ansys Optics: safe mode and MATLAB file persistence | Accessed 2026-11-26 | [Safe mode](https://optics.ansys.com/hc/en-us/articles/360044709054-Running-script-in-safe-mode), [matlabsave](https://optics.ansys.com/hc/en-us/articles/360034928113-matlabsave-Script-command), [matlabload](https://optics.ansys.com/hc/en-us/articles/360034408034-matlabload-Script-command) | Incomplete native handoffs without disabled rm/cp/mv commands; numeric MAT import | current |
| REF-012 | Ansys Optics: named object count and properties | Accessed 2026-11-26 | [getnamednumber](https://optics.ansys.com/hc/en-us/articles/360034408594-getnamednumber-Script-command), [getnamed](https://optics.ansys.com/hc/en-us/articles/360034408574-getnamed-Script-command) | Native persistent scene updates by object name | current |
| REF-013 | MathWorks MAT versions and h5py references | Accessed 2026-11-26 | [MAT versions](https://www.mathworks.com/help/matlab/import_export/mat-file-versions.html), [HDF5 references](https://docs.h5py.org/en/stable/refs.html) | Offline v7.3 numeric struct/cell import, confirmed against a MAT file written by local MODE v221 | current |
| REF-014 | Ansys Optics: script error handling and property-name detection | Accessed 2026-11-26 | [try](https://optics.ansys.com/hc/en-us/articles/360034928513-try-Script-command), [findstring](https://optics.ansys.com/hc/en-us/articles/360034405954-findstring-Script-command) | Preserve native error details and detect the optional FDE autoscale property; installed v221 support was inspected directly, separately from current documentation | current |

Use a short, stable ID such as `REF-001`. In **Relevance to workflow**, name the requirement, model assumption, input, interface, or validation case supported by the source. In **Status**, use `current`, `superseded`, or `pending review`.

## Guarded tracking and monotone splines (2026-11-27)

- REF-009: [Ansys getdata](https://optics.ansys.com/hc/en-us/articles/360034409834-getdata-Script-command).
  Raw MODE field access; the installed v221 command is reused unchanged.
- REF-010: [Ansys overlap](https://optics.ansys.com/hc/en-us/articles/360034405254-overlap-Script-command).
  Documents mode alignment and the E/H power-overlap definition. The project's
  normalized transverse-E similarity is explicitly a different tracking metric;
  no post-v221 rectilinear-dataset overlap API is introduced.
- REF-011: [SciPy BSpline](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html).
  Basis representation and derivative API. The ordered-coefficient guarantee
  follows from nonnegative lower-degree derivative basis functions; the new
  parameterization does not replace the cubic spline or its knots.

## Sweep anchors (v0.27.0, 2026-11-27)

- REF-015: [SciPy PchipInterpolator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html).
  Shape-preserving interpolation through specified anchors; C1 continuity, with
  potentially discontinuous second derivatives. Used only for geometry interpolation.
- REF-002 and REF-004 motivate sequential width/detuning then separation/coupling
  design. The finite-grid minimax path, table checks and PCHIP representation are
  explicitly named project alternatives, not algorithms claimed from those papers.

## Capacity-based Blackman targets (2026-11-30)

- REF-002, equations (3)-(7), specifies separate detuning and coupling amplitudes
  and the reference ratio kappa_max/delta_beta_max=0.5. REF-004 supplies the
  vertical width/separation context. The
  [feasible-kappa policy](../methods/feasible-kappa.md) measures sampled capacity,
  preserves D and freezes a smaller coupling target when necessary. This is an
  explicitly named project alternative, not a method or performance guarantee
  attributed to those papers. It preserves existing transverse-convergence limits.

## Mandatory 17-anchor stages (2026-11-30)

- REF-002/004 motivate the separate width/detuning then offset/coupling procedure.
  The user requested 17 fixed geometry knots, independent objectives, frozen
  widths and cubic interpolation. [sequential_17_anchor_v1](../methods/sequential-17-anchors.md)
  implements this as a named project alternative with PCHIP (REF-015), independent
  coefficient sampling and mandatory direct midpoint checks. This is not a claim
  of convergence, exact broadband reachability or physical adiabatic performance.

## Consistent slab reference (v0.27.1, 2026-11-27)

- REF-016: local MODE background diagnostic, 56 fresh solves, November 27, 2026:
  `outputs/block2_checkout/diagnostics/block2_negative_kappa_validation_20261127_run01/validation_report.md`
  in the original project workspace. Matched slab backgrounds remove the large
  endpoint extraction residual in the tested sections. Subsequent numerical
  study `outputs/block2_checkout/diagnostics/mesh_study_20261127_run02/report.md`
  completed 120 solves but failed the vertical mesh gate. Current as diagnostic
  evidence; neither convergence certification nor physical validation.
  [Implementation and validation boundary](../methods/retained-slabs.md).

## Single-wavelength design (v0.29.0, 2026-11-30)

- User-authorized `single_wavelength_v1`: default 1310 nm for design and all block
  checks, with optional frozen-geometry spectral assessment. This is a named
  project alternative to the historical band-edge policy; REF-002/004 motivate
  the separate detuning/coupling design, not a bandwidth or performance claim.
- [Ansys FDE material settings](https://optics.ansys.com/hc/en-us/articles/360034916973-FDE-solver-Simulation-object),
  reviewed 2026-11-30: sampled-material interpolation and independent fitting
  interval. The implementation preserves material support sampling when the
  design wavelength axis becomes a singleton. Installed v221 primitives remain
  unchanged. See [method and compatibility](../methods/single-wavelength.md).
