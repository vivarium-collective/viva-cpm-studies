"""M2 acellular-sheath tests (Task 4).

The 8891fb0 spike built a confining sheath by FREEZING the mound's own outer cells into
ECM, which entangled confinement with cell DEPLETION (the inner climbing-spore count
dropped). ``culmination_acellular_sheath`` fixes that with route A: a ring of DEDICATED
reserved pillars (``SHEATH_RESERVE``), minted pre-finalize, inert during the mound, then
type-switched to a stiff cohesive ECM tube at culmination onset. Because the wall is
dedicated extra cells, no climbing prespore is ever converted -- the inner pool is
preserved. The sheath + the differentiated-type contacts (6-10) are declared PRE-finalize
via ``build_aggregation_scene(pre_finalize_hook=...)``, repairing the finalize-lock no-op;
that the activated pillars persist as a stiff ECM wall (``n_wall_ecm``) is the proof the
pre-declared contacts took effect.

Steps are kept small: none of the three acceptance criteria depend on mound COMPACTNESS
(the inner count is fixed at differentiation; the wall activates regardless; the
oscillator fires within ~200 MCS), so a short mound suffices. The sheath arm uses a culm
>= one oscillator period (~2000 MCS) so a field crest is always caught regardless of
phase; the no-sheath arm only needs the inner count, fixed before the culm loop, so it
runs a 1-step culm.
"""
from __future__ import annotations

from viva_cpm_studies.dicty.culmination_acellular_sheath import (
    N_PILLARS, run_acellular_sheath_culmination)

MOUND_MCS = 1500
CULM_SHEATH = 2000     # >= one oscillator period, so a field crest is always sampled
CULM_PROBE = 1         # no-sheath arm: inner count is set at differentiation, pre-culm


def test_sheath_confines_without_depleting():
    """After sheath application: (a) a real stiff wall exists, (b) the inner climbing-
    prespore pool is PRESERVED vs the no-sheath case (unlike 8891fb0), (c) the cAMP
    oscillator still sustains with signal_gated=True."""
    sh = run_acellular_sheath_culmination(
        seed=1, oscillate=True, gravity_strength=0.0, sheath=True,
        mound_mcs=MOUND_MCS, culm_mcs=CULM_SHEATH, signal_gated=True)
    no = run_acellular_sheath_culmination(
        seed=1, oscillate=True, gravity_strength=0.0, sheath=False,
        mound_mcs=MOUND_MCS, culm_mcs=CULM_PROBE, signal_gated=True)

    # (a) a real wall: the full dedicated ring is present AND survived as a stiff ECM tube
    # (if the pre-finalize ECM contacts had been a no-op, the pillars would not cohere /
    # persist as ECM). No climber is part of it -- it is extra cells.
    assert sh["n_sheath"] == N_PILLARS, f"expected {N_PILLARS} sheath pillars, got {sh['n_sheath']}"
    assert sh["n_sheath"] > 0
    assert sh["n_wall_ecm"] >= N_PILLARS - 2, (
        f"stiff ECM wall did not survive: {sh['n_wall_ecm']}/{sh['n_sheath']} still ECM")
    assert no["n_sheath"] == 0 and no["n_wall_ecm"] == 0

    # (b) inner climbing-prespore PRESERVED vs no-sheath (NOT reduced as in 8891fb0,
    # whose sheath consumed outer prespore). Dedicated pillars -> identical inner pool.
    assert sh["n_inner_spore"] > 0
    assert sh["n_inner_spore"] == no["n_inner_spore"], (
        f"sheath depleted the climbing pool: {sh['n_inner_spore']} vs no-sheath "
        f"{no['n_inner_spore']}")

    # (c) oscillator field still sustains with gating ON (peak over the culm phase; the
    # instantaneous value is phase-dependent because the oscillator is periodic).
    assert sh["field_amp"] > 0.5, f"oscillator did not sustain under the sheath: {sh['field_amp']}"
