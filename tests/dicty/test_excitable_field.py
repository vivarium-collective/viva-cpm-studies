import numpy as np
import pytest
from viva_cpm.cpm_core import World

from viva_cpm_studies.dicty.camp_kinetics import CampParams
from viva_cpm_studies.dicty.excitable_field import ExcitableField

P = CampParams.from_bands_yaml()


def make(dims=(80, 80, 1), boundary="noflux", dt=None, a=None):
    w = World(dims, boundary, 1, 10.0)
    d = P.D / P.dx**2
    f = w.add_field("camp", d, 0.0)
    w.set_field_dynamics(f, P.dt if dt is None else dt, 1)
    w.finalize(1)
    return w, f


def field(ef, shape):
    return np.asarray(ef.world.field_conc(ef.field_idx)).reshape(shape[::-1][:2] if False else (shape[1], shape[0]))


def radius(c, center, thr=0.5):
    ys, xs = np.nonzero(c > thr)
    if len(xs) == 0:
        return 0.0
    return float(np.max(np.hypot(xs - center[0], ys - center[1])))


def test_point_stimulus_propagates_outward():
    w, f = make()
    ef = ExcitableField(w, f, P, P.dt, 1)
    ef.stimulate_site((40, 40, 0), radius=2)
    rs = []
    for i in range(300):
        ef.step()
        if i % 100 == 99:
            rs.append(radius(field(ef, (80, 80)), (40, 40)))
    assert rs[0] < rs[1] < rs[2]


def test_lattice_wave_speed_matches_oracle():
    w, f = make(dims=(160, 160, 1))
    ef = ExcitableField(w, f, P, P.dt, 1)
    ef.stimulate_site((80, 80, 0), radius=2)
    t, r = [], []
    for i in range(1, 701):
        ef.step()
        if i % 25 == 0 and i >= 200:
            t.append(i); r.append(radius(field(ef, (160, 160)), (80, 80)))
    slope = np.polyfit(t, r, 1)[0]  # grid pts / step
    speed = slope * P.um_per_grid * 60.0 / P.s_per_step  # um/min
    assert speed == pytest.approx(P.wave_speed, rel=P.wave_speed_rel)


def test_counterpropagating_waves_annihilate():
    w, f = make(dims=(200, 20, 1))
    ef = ExcitableField(w, f, P, P.dt, 1)
    for y in range(20):
        ef.stimulate_site((20, y, 0), radius=0)
        ef.stimulate_site((179, y, 0), radius=0)
    for _ in range(2500):
        ef.step()
    c = field(ef, (200, 20))
    assert (c > 0.5).sum() == 0
    assert (c > 0.3).sum() == 0


def test_stability_rejects_unstable_dt():
    w, f = make(dt=0.01)
    with pytest.raises(ValueError):
        ExcitableField(w, f, P, dt=0.1, substeps=1)  # 0.1*7.3*4 > 1


def test_refractory_tracks_sites_not_cells():
    w = World((30, 30, 1), "noflux", 1, 10.0)
    f = w.add_field("camp", P.D / P.dx**2, 0.0)
    w.set_field_dynamics(f, P.dt, 1)
    cid = w.add_cell(1, 16.0, 5.0, 16.0, 1.0)
    w.seed_block(cid, 5, 5, 0, 9, 9, 1)
    w.finalize(1)
    ef = ExcitableField(w, f, P, P.dt, 1)
    assert len(ef.v) == 30 * 30 * 1
    ef.stimulate_site((20, 20, 0), radius=1)
    for _ in range(100):
        ef.step()
    v_before = ef.v.copy()
    assert v_before[20 + 20 * 30] > 0 and v_before[5 + 5 * 30] == pytest.approx(0, abs=1e-6)
    w.step(5)  # cells may move; medium state is addressed by site and independent
    assert np.array_equal(ef.v, v_before)
    assert ef.v.shape == (900,)


def test_boundary_behavior_matches_config():
    # wave launched at the left edge: periodic wraps to the right edge, noflux does not
    reached = {}
    for b in ("periodic", "noflux"):
        w, f = make(dims=(60, 10, 1), boundary=b)
        ef = ExcitableField(w, f, P, P.dt, 1)
        for y in range(10):
            ef.stimulate_site((0, y, 0), radius=0)
        mx = 0.0
        for _ in range(60):
            ef.step()
            mx = max(mx, field(ef, (60, 10))[:, 59].max())
        reached[b] = mx
    assert reached["periodic"] > 0.3 and reached["noflux"] < 0.05
