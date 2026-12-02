"""Explicit single-point reconstruction of D'heer et al., OE 26, 19877 (2018).

The film/liquid indices are the paper's 1550 nm anchors, not dispersion fits.
The silicon anchor was read using getindex from installed MODE v221's
Si (Silicon) - Palik database on 2026-12-02; it is not supplied by the paper.
"""
LEGACY_STACK = 'oxide_halfspace_v23'
PAPER_STACK = 'paper_vertical_1550_v1'
PAPER_WAVELENGTH_M = 1.55e-6
PAPER_TEMPERATURE_K = 298.15
BOTTOM_OXIDE = 'VLAC_Paper1550_BottomOxide'
SPACER_OXIDE = 'VLAC_Paper1550_SpacerOxide'
NITRIDE = 'VLAC_Paper1550_SiN'
SUBSTRATE = 'VLAC_Paper1550_Si_Palik_v221_anchor'
SUBSTRATE_INDEX = 3.4763795526495227


def upper_search_index(width_m, liquid_index):
    """Eigensolver seed only, calibrated to the two fixed endpoint diagnostics."""
    fraction = min(1.,max(0.,(width_m-.9e-6)/.7e-6))
    return (1.55 if liquid_index<1.5 else 1.6)+.05*fraction


def geometry_signature(values):
    """Keep historical handoff signatures unchanged when the opt-in is absent."""
    result = dict(values)
    if result.get('stack_model', LEGACY_STACK) == LEGACY_STACK:
        result.pop('stack_model', None)
    return result
