import numpy as np
import pytest
from viva_cpm.cpm_core import World

from viva_cpm_studies.dicty.camp_kinetics import CampParams
from viva_cpm_studies.dicty.excitable_field import ExcitableField
from viva_cpm_studies.dicty.scenes import (
    MCS, MIN_STREAM, REFR, RESP, TEMP, build_streaming_scene,
    net_displacement_toward_pacemaker)
from viva_cpm_studies.dicty.wavefront_chemotaxis import WavefrontChemotaxis

P = CampParams.from_bands_yaml()
THRESH = MIN_STREAM   # sites; streaming threshold (clear vs ~3-site no-wave noise)


def trial(*, gated=True, pace=True, seed=1, mcs=MCS):
    """Returns (net displacement toward pacemaker [+ = toward], wc)."""
    _, _, wc, _ = build_streaming_scene(gated=gated, pace=pace, seed=seed)
    return net_displacement_toward_pacemaker(wc.run(mcs)), wc


@pytest.mark.parametrize("seed", [1, 2])
def test_streaming_toward_pacemaker(seed):
    d, _ = trial(seed=seed)
    assert d > THRESH   # positive = toward pacemaker at x=0


@pytest.mark.parametrize("seed", [1, 2])
def test_knockout_gate_rectifies_streaming(seed):
    d_on, _ = trial(gated=True, seed=seed)
    d_ko, _ = trial(gated=False, seed=seed)
    assert d_ko < THRESH            # no streaming toward the pacemaker
    assert d_on > d_ko + THRESH     # gate is what rectifies the motion


def test_no_wave_no_net_motion():
    d, _ = trial(pace=False)
    assert abs(d) < THRESH


def test_gate_follows_field_thresholds():
    # the gate uses CampParams thresholds: with no wave every cell is refractory-type
    _, wc = trial(pace=False, mcs=5)
    assert all(t == REFR for i, t in enumerate(wc.world.cell_types())
               if i in wc.cell_ids)
    assert all(c <= P.c_th for c, v in wc.cell_state().values())


def _gate_world():
    w = World((20, 20, 1), "noflux", 1, TEMP)
    ef = ExcitableField.create(w, "camp", P, a=P.a_relay)
    cid = w.add_cell(RESP, 36.0, 2.0, 24.0, 0.5)
    w.seed_block(cid, 5, 5, 0, 11, 11, 1)
    w.finalize(1)
    wc = WavefrontChemotaxis(w, ef, P, responsive_type=RESP, refractory_type=REFR,
                             cell_ids=[cid])
    return w, ef, wc, cid


def _set_state(w, ef, cid, c, v):
    for x in range(5, 11):
        for y in range(5, 11):
            w.field_add_source_at(ef.field_idx, x, y, 0, c)
    ef.v[:] = 0.0
    for x in range(5, 11):
        for y in range(5, 11):
            ef.v[ef.site(x, y)] = v


@pytest.mark.parametrize("c,v,expected", [
    (P.c_th * 4, P.r_th / 4, RESP),    # c > c_th and v < r_th: rising front -> on
    (P.c_th * 4, P.r_th * 2, REFR),    # c > c_th but v >= r_th: refractory -> off
    (P.c_th * 4, P.r_th, REFR),        # v == r_th is not < r_th -> off
    (P.c_th / 4, P.r_th / 4, REFR),    # c <= c_th: resting -> off
])
def test_gate_decision_direct(c, v, expected):
    w, ef, wc, cid = _gate_world()
    _set_state(w, ef, cid, c, v)
    cs, vs = wc.cell_state()[cid]
    assert (cs > P.c_th) == (c > P.c_th) and vs == pytest.approx(v)
    wc.gate()
    assert w.cell_types()[cid] == expected
    # a flipped state toggles it back (type is re-decided every call)
    _set_state(w, ef, cid, 0.0, 0.0)
    ef.v[:] = P.r_th * 2
    wc.gate()
    assert w.cell_types()[cid] == REFR
