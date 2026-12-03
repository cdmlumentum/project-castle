# Full-domain endpoint ratio alternative

`python tools/run_vlac.py ratio-refine --config CONFIG --out NEW_OUTPUT`
implements `full_domain_endpoint_ratio_v1` for the 1310 nm, 0.7 um gap,
1.5 um lower-guide candidate. It is a local ratio-targeted alternative to the
standard maximin endpoint search, not a new global optimum claim.

The reference pair is 0.9358771158340885 / 1.3458227080677202 um.
The phase-width seed is 1.1069985555218707 um. The user-authorized preferred
ratio range is 0.4995–0.5005 with endpoint mismatch below 0.1%; Block 2 may
proceed with relative ratio error strictly below 1% around 0.5 after required
numerical, fresh verification, mode and endpoint consistency checks pass.

The literal ratio uses Re(kappa) at the directly solved aligned near-zero
detuning section divided by the maximum absolute real cross-state detuning at
the actual signed endpoints. It is separate from Block 1's maximin D across
both states. Neither raw coupling nor detuning is rescaled.

Three sections undergo independent 2x x/y refinement, combined 2x/4x (8x if
necessary), and independent fixed-lattice x/top/bottom padding checks at
1.25x and 1.5x margin factors. Existing Block 0 sample comparisons and absolute
ratio change below 0.00025 are required. This focused study issues no Block 0
envelope certificate. Tested production settings remain frozen during width
selection. Native calibration samples preserve actual endpoint positions;
the recentered isolated sampler is deliberately not used for these checks.

Each endpoint gets 9 direct widths over +/-10 nm and at most 24 bracket
bisections; the phase section uses +/-5 nm. Selection uses the best directly
observed optical residual, not width termination or an interpolated beta.
Actual endpoint offsets are retained throughout. Six uncached full-domain
mode solves verify cross/bar endpoint records, followed by strict endpoint
consistency. The actual selected pair is rechecked against a further combined
mesh refinement and combined fixed-lattice domain expansion; the production
adapter must reproduce the tested profile's saved coefficients. Ordinary
schema-6 export follows only after these checks pass. Numerical rejection stops before
Block 2; an execution failure does not authorize relaxed gates.

Block 2 retains the existing 17-anchor workflow and mandatory 33+ direct
locations, freezes widths before offset fitting, and performs the configured
offset/coefficient refinements without a soft completion deferral. Local ratio
success cannot establish full-profile capacity, mesh convergence throughout
the taper, propagation performance, or physical device validation.
