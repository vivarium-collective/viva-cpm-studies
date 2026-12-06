import numpy as np
import pytest
from viva_cpm.cpm_core import World

from viva_cpm_studies.dicty.camp_kinetics import CampParams
from viva_cpm_studies.dicty.excitable_field import ExcitableField

P = CampParams.from_bands_yaml()


def make(dims=(80, 80, 1), boundary="noflux", dt=None, cells=None):
    """World + ExcitableField via the supported factory (decay=0, d=D/dx^2)."""
    w = World(dims, boundary, 1, 10.0)
    ef = ExcitableField.create(w, "camp", P, dt)
    if cells:
        cells(w)
    w.finalize(1)
    return w, ef


def field(ef):
    nx, ny, nz = ef.dims
    return np.asarray(ef.world.field_conc(ef.field_idx)).reshape(ny, nx)


def radius(c, center, thr=0.5):
    ys, xs = np.nonzero(c > thr)
    if len(xs) == 0:
        return 0.0
    return float(np.max(np.hypot(xs - center[0], ys - center[1])))


def test_point_stimulus_propagates_outward():
    w, ef = make()
    ef.stimulate_site((40, 40, 0), radius=2)
    rs = []
    for i in range(300):
        ef.step()
        if i % 100 == 99:
            rs.append(radius(field(ef), (40, 40)))
    assert rs[0] < rs[1] < rs[2]


def test_lattice_wave_speed_matches_oracle():
    # planar axis-aligned front (avoids the faster lattice diagonal)
    w, ef = make(dims=(200, 10, 1))
    for y in range(10):
        ef.stimulate_site((10, y, 0), radius=0)
    t, xf = [], []
    for i in range(1, 1501):
        ef.step()
        if i % 50 == 0 and i >= 300:
            xs = np.nonzero(field(ef)[5] > 0.5)[0]
            t.append(i); xf.append(xs.max())
    slope = np.polyfit(t, xf, 1)[0]  # grid pts / step
    speed = slope * P.um_per_grid * 60.0 / P.s_per_step  # um/min
    assert speed == pytest.approx(P.wave_speed, rel=P.wave_speed_rel)


def _collide(refractory, steps):
    w, ef = make(dims=(200, 20, 1))
    for y in range(20):
        ef.stimulate_site((20, y, 0), radius=0)
        ef.stimulate_site((179, y, 0), radius=0)
    halves = {}
    for i in range(1, steps + 1):
        ef.step()
        if not refractory:
            ef.v[:] = 0.0
        if i in (600, 1700):
            c = field(ef)
            halves[i] = ((c[:, :100] > 0.5).any(), (c[:, 100:] > 0.5).any(),
                         (c > 0.5).sum())
    return halves


def test_counterpropagating_waves_annihilate():
    h = _collide(True, 1700)
    assert h[600][0] and h[600][1]          # two fronts exist before collision
    assert h[1700][2] == 0                  # none after meeting (pass-through
    # waves would still be inside the domain at ~x=130 at this time)


def test_control_without_refractory_waves_survive():
    h = _collide(False, 1700)
    assert h[600][0] and h[600][1]
    assert h[1700][2] > 0   # non-refractory medium: excitation persists


def test_stability_rejects_unstable_dt():
    w = World((10, 10, 1), "noflux", 1, 10.0)
    with pytest.raises(ValueError):
        ExcitableField.create(w, "camp", P, dt=0.1)  # 0.1*7.3*4 > 1


def test_create_enforces_zero_decay_and_mapped_d():
    # a lone peak must conserve mass under pure diffusion: decay really is 0
    w = World((11, 11, 1), "periodic", 1, 10.0)
    ef = ExcitableField.create(w, "camp", P)
    w.finalize(1)
    w.field_add_source_at(ef.field_idx, 5, 5, 0, 1.0)
    w.advance_fields(1)
    c = field(ef)
    assert c.sum() == pytest.approx(1.0, abs=1e-5)
    assert c[5, 4] == pytest.approx(P.dt * P.D / P.dx**2, rel=1e-3)


def test_refractory_is_indexed_by_site_x_plus_y_nx():
    nx, ny = 30, 20  # non-square, asymmetric stimulus: transposed index would differ
    def cells(w):
        cid = w.add_cell(1, 16.0, 5.0, 16.0, 1.0)
        w.seed_block(cid, 2, 2, 0, 6, 6, 1)
    w, ef = make(dims=(nx, ny, 1), cells=cells)
    assert len(ef.v) == nx * ny
    ef.stimulate_site((22, 4, 0), radius=0)
    for _ in range(60):
        ef.step()
    w.step(5)
    sx = 22 + 4 * nx
    st = 4 + 22 * ny  # transposed (y + x*ny): in range, must stay at rest
    assert ef.site(22, 4) == sx
    assert ef.v[sx] == ef.v.max() > 0
    assert st != sx and ef.v[st] < 1e-6
    assert ef.v[2 + 2 * nx] < 1e-6  # cell location not special


def test_boundary_behavior_matches_config():
    # wave launched at the left edge: periodic wraps to the right edge, noflux does not
    reached = {}
    for b in ("periodic", "noflux"):
        w, ef = make(dims=(60, 10, 1), boundary=b)
        for y in range(10):
            ef.stimulate_site((0, y, 0), radius=0)
        mx = 0.0
        for _ in range(60):
            ef.step()
            mx = max(mx, field(ef)[:, 59].max())
        reached[b] = mx
    assert reached["periodic"] > 0.3 and reached["noflux"] < 0.05


def test_pacemaker_emits_repeated_waves():
    w, ef = make(dims=(200, 5, 1))
    for y in range(5):
        ef.pacemaker((0, y, 0), period=1200)
    fronts = 0
    prev = False
    for i in range(1, 2300):
        ef.step()
        row = field(ef)[2]
        up = bool(row[40] > 0.5)
        if up and not prev:
            fronts += 1
        prev = up
    assert fronts >= 2
