import numpy as np
import pytest
from viva_cpm.cpm_core import World

from viva_cpm_studies.dicty.camp_kinetics import CampParams
from viva_cpm_studies.dicty.excitable_field import ExcitableField
from viva_cpm_studies.dicty.wavefront_chemotaxis import (
    DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis)

P = CampParams.from_bands_yaml()
NX, NY, MCS, PERIOD, TEMP = 100, 24, 3000, 1200, 4.0
THRESH = 6.0   # sites; streaming threshold (clear vs ~3-site no-wave noise)
RESP, REFR = 1, 2


def trial(*, gated=True, pace=True, seed=1, mcs=MCS):
    w = World((NX, NY, 1), "noflux", 1, TEMP)
    ef = ExcitableField.create(w, "camp", P, a=P.a_relay)
    ids = []
    for i in range(5):
        for j in range(3):
            cid = w.add_cell(RESP, 36.0, 2.0, 24.0, 0.5)
            x0, y0 = 60 + i * 7, 2 + j * 7
            w.seed_block(cid, x0, y0, 0, x0 + 6, y0 + 6, 1)
            ids.append(cid)
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            w.set_contact(a, b, 8.0 if (a == 0 or b == 0) else 4.0)
    w.set_contact(1, 1, 2.0)
    w.finalize(seed)
    if pace:
        for y in range(NY):
            ef.pacemaker((0, y, 0), period=PERIOD)
    wc = WavefrontChemotaxis(w, ef, P, responsive_type=RESP, refractory_type=REFR,
                             lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=ids,
                             gated=gated)
    tr = wc.run(mcs)
    return tr[-1][0] - tr[0][0], wc


@pytest.mark.parametrize("seed", [1, 2])
def test_streaming_toward_pacemaker(seed):
    dx, _ = trial(seed=seed)
    assert dx < -THRESH   # pacemaker at x=0, cells start at x>=60


@pytest.mark.parametrize("seed", [1, 2])
def test_knockout_gate_abolishes_streaming(seed):
    dx_on, _ = trial(gated=True, seed=seed)
    dx_ko, _ = trial(gated=False, seed=seed)
    assert dx_ko > -THRESH          # no streaming toward the pacemaker
    assert dx_on < dx_ko - THRESH   # gate is what rectifies the motion


def test_no_wave_no_net_motion():
    dx, _ = trial(pace=False)
    assert abs(dx) < THRESH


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
