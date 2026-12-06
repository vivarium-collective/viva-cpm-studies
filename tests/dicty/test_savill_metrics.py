import numpy as np

from viva_cpm_studies.dicty import savill_metrics as M
from viva_cpm_studies.dicty.savill_aggregation import (AUTO, PRESPORE, PRESPORE_REFR,
                                                       PRESTALK, PRESTALK_REFR)
from viva_cpm_studies.dicty.savill_run import run_condition, summarise


def test_wave_period_sinusoid():
    # period 1000 MCS sampled every 4 -> 1000*0.3/60 = 5 min
    t = np.arange(0, 6000, 4)
    f = 0.5 + 0.5 * np.sin(2 * np.pi * t / 1000)
    assert abs(M.camp_wave_period(f, (4, 4, 4), (1, 1), sample_every=4) - 5.0) < 0.05


def test_wave_period_2d_snapshots_and_flat():
    t = np.arange(0, 4000, 10)
    f = np.zeros((len(t), 4 * 4 * 2)); f[:, 1 + 2 * 4] = 0.5 + 0.5 * np.sin(2 * np.pi * t / 600)
    assert abs(M.camp_wave_period(f, (4, 4, 2), (1, 2), sample_every=10) - 3.0) < 0.05
    assert np.isnan(M.camp_wave_period(np.zeros(100), (4, 4, 2), (1, 1)))


def test_initial_composition():
    types = [0, AUTO, AUTO, PRESTALK, PRESTALK_REFR, PRESPORE, PRESPORE, PRESPORE, PRESPORE_REFR]
    c = M.initial_composition(types)
    assert c == {"n_autocycling": 2, "n_prestalk": 2, "n_prespore": 4, "prestalk_fraction": 2 / 6}


def test_mean_cell_volume():
    v = np.array([[9, 40, 40], [9, 30, 50]], float)   # col 0 = medium
    assert abs(M.mean_cell_volume(v, 50.0, types=[0, 2, 3]) - 40 / 50) < 1e-12


def test_anterior_fraction_hand_placed():
    # 6 cells (ids 1..6) at z=0..5; types: ids 5,6 prestalk on top -> all anterior
    types = [0, 3, 3, 3, 3, PRESTALK, PRESTALK]
    top = np.array([[0, 0, 0]] + [[0, 0, z] for z in range(6)], float)
    flipped = top.copy(); flipped[:, 2] = 5 - flipped[:, 2]; flipped[0] = 0
    out = M.prestalk_anterior_fraction([top, flipped], types, axis=2)
    assert out[0] == 1.0 and out[1] == 0.0
    # centre_xy radius filter excludes far cells
    far = top.copy(); far[5:, 0] = 100
    assert np.isnan(M.prestalk_anterior_fraction([far], types, centre_xy=(0, 0), r_agg=5)[0])


def test_aggregation_progress():
    types = [0, PRESTALK, PRESPORE, PRESPORE]
    coms = np.array([[[0, 0, 0], [20, 0, 0], [20, 0, 0], [0, 20, 0]],
                     [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 20, 0]]], float)
    p = M.aggregation_progress(coms, (0, 0), types, r_core=8)
    assert p["n_core"] == [0, 2] and abs(p["core_occupancy"][1] - 2 / 3) < 1e-12
    assert p["mean_dist"][1] < p["mean_dist"][0]


def test_stages_detects_stream_then_mound():
    types = [0] + [PRESPORE] * 6
    # radial chain along +x moves inward 4 voxels per sample (window=1) -> stream;
    # then everything collapses into the core -> mound
    def frame(shift):
        return np.array([[0, 0, 0]] + [[15 + 5 * i - shift, 0, 0] for i in range(5)] + [[0, 40, 0]], float)
    t_end = np.array([[0, 0, 0]] + [[i % 3, i // 3, 0] for i in range(6)], float)
    coms = np.stack([frame(0), frame(4), frame(8), t_end])
    s = M.developmental_stages(coms, types, (0, 0), zextent=[3, 3, 3, 7], window=1)
    assert s["streams"] == 1 and s["mound"] == 3 and s["ordered"] is True
    # static chain: no stream
    st = M.developmental_stages(np.stack([frame(0)] * 3), types, (0, 0), window=1)
    assert st["streams"] is None and st["ordered"] is None


def test_deferred_stubs():
    for f in (M.group_vs_single_speed,):
        try:
            f()
        except NotImplementedError:
            continue
        raise AssertionError


def test_runner_load_bearing_direction():
    # short run, small lattice would not mound; use default scene, 1500 MCS
    gain = {}
    for name in ("baseline", "no_wave", "ungated"):
        r = run_condition(name, mcs=1500, seed=1)
        assert r["coms"].shape[0] == 1500 // 20 + 1 and np.isfinite(r["coms"]).all()
        gain[name] = summarise(r)["occ"][2]
    assert gain["baseline"] > gain["no_wave"] and gain["baseline"] > gain["ungated"], gain


# ---- diagnostics (tip / radial sorting)
def _sort_cfg(prestalk_high):
    import numpy as np
    from viva_cpm_studies.dicty.savill_aggregation import PRESTALK, PRESPORE, PRESTALK_REFR
    types = np.array([0, PRESTALK, PRESTALK_REFR, PRESPORE, PRESPORE, PRESPORE, PRESPORE])
    f = np.zeros((7, 3)); f[:, 0] = 24; f[:, 1] = 24
    f[1:3, 2] = 10 if prestalk_high else 2
    f[3:, 2] = 2 if prestalk_high else 10
    return np.stack([f, f]), types


def test_tip_sorting_sign():
    from viva_cpm_studies.dicty import savill_metrics as M
    c, t = _sort_cfg(True)
    r = M.tip_sorting(c, t, (24, 24))
    assert r["dz"][0] == 8 and r["top_frac"][0] == 1.0
    c, t = _sort_cfg(False)
    r = M.tip_sorting(c, t, (24, 24))
    assert r["dz"][0] == -8 and r["top_frac"][0] == 0.0


def test_radial_sorting_core():
    import numpy as np
    from viva_cpm_studies.dicty import savill_metrics as M
    c, t = _sort_cfg(True)
    c = c.copy(); c[:, 1:3, 0] = 25; c[:, 3:, 0] = 24 + 20   # prestalk at core, prespore at shell
    r = M.radial_sorting(c, t, (24, 24))
    assert r["dd"][0] < 0 and r["core_diff"][0] == 1.0


# ---------------------------------------------------------------- slug stage
def _slug_frames(T=6, speed=2.0, prestalk_front=True):
    """Hand-built slug crawling along -y: 6 cells in a line (ids 1..6), cell 1 at
    the rear ... cell 6 at the front; ids 5,6 prestalk (front) or 1,2 (rear)."""
    types = [0, 3, 3, 3, 3, PRESTALK, PRESTALK] if prestalk_front else \
            [0, PRESTALK, PRESTALK, 3, 3, 3, 3]
    frames = []
    for k in range(T):
        f = np.zeros((7, 3))
        for i in range(1, 7):
            f[i] = [10.0, 30.0 - 3.0 * (i - 1) - speed * k + 15, 1.0][:3]
        frames.append(f)
    return np.stack(frames), types


def test_slug_com_displacement_and_direction():
    coms, types = _slug_frames()
    r = M.slug_com_displacement(coms, types, 0)
    assert abs(r["displacement"] - 2.0 * 5) < 1e-6
    assert r["direction"][1] < -0.99 and abs(r["direction"][0]) < 1e-9
    assert r["straightness"] > 0.99 and r["aggregate_fraction"] == 1.0
    still = M.slug_com_displacement(np.stack([coms[0]] * 4), types, 0)
    assert still["displacement"] == 0.0


def test_slug_anterior_fraction_follows_crawl_axis():
    coms, types = _slug_frames(prestalk_front=True)
    out = M.slug_anterior_fraction(coms, types, start=0)
    assert all(abs(v - 1.0) < 1e-9 for v in out)       # prestalk lead the crawl
    coms, types = _slug_frames(prestalk_front=False)
    out = M.slug_anterior_fraction(coms, types, start=0)
    assert all(v == 0.0 for v in out)                  # prestalk trail
    # before the slug phase (k < start) the mound z-axis is used: all z equal -> the
    # top-third mask is everything (>= quantile of constant) so fraction is 1.0
    c0, t0 = _slug_frames(prestalk_front=False)
    assert M.slug_anterior_fraction(c0, t0, start=3)[0] == 1.0


def test_monotone_rise():
    rho, a, b = M.monotone_rise(np.linspace(0.3, 0.5, 25))
    assert abs(rho - 1.0) < 1e-9 and a < b
    assert abs(M.monotone_rise(np.linspace(0.5, 0.3, 25))[0] + 1.0) < 1e-9


def _wave_fixture(anterior_first):
    """Slug along +x (crawl +x), 3 stationary-ish cells; a wave crosses field
    columns at speed 1 col/4 MCS from the front (anterior_first) or the rear."""
    T, ny, nx = 60, 8, 40
    steps = np.arange(0, T * 4, 4)
    types = [0, 3, 3, 3]
    coms = np.zeros((2 + 1, 4, 3))
    coms = np.stack([np.array([[0, 0, 0], [12, 4, 1], [16, 4, 1], [20, 4, 1]], float)] * 2)
    coms[1, :, 0] += 4.0 * (coms[1] != 0)[:, 0]   # crawl +x
    cst = np.array([0, steps[-1]])
    f = np.zeros((T, ny, nx), np.float16)
    for k in range(T):
        x0 = (30 - 0.6 * k) if anterior_first else (6 + 0.6 * k)   # wave centre column
        f[k, :, :] = np.exp(-((np.arange(nx) - x0) ** 2) / 8.0)[None, :]
    return f, steps, coms, cst, types


def test_wave_axis_direction_both_ways():
    for ant_first, want in ((True, "anterior_to_posterior"), (False, "posterior_to_anterior")):
        f, fs, coms, cst, types = _wave_fixture(ant_first)
        r = M.wave_axis_direction(f, fs, coms, cst, types, 0, window=300)
        assert r["direction"] == want, (ant_first, r)


def test_surface_tension_hierarchy():
    from viva_cpm_studies.dicty import savill_aggregation as sa
    g = sa.surface_tensions()
    assert g["k"] < g["p"]
    assert sa._J(sa.PRESTALK, sa.MEDIUM) < sa._J(sa.PRESPORE, sa.MEDIUM)
    assert sa._J(sa.AUTO, sa.MEDIUM) == sa._J(sa.PRESTALK_REFR, sa.MEDIUM)
    assert sa._J(sa.PRESTALK, sa.PRESTALK) < sa._J(sa.PRESTALK, sa.PRESPORE)
    assert sa._J(sa.PRESPORE, sa.PRESPORE) < sa._J(sa.PRESTALK, sa.PRESPORE)


def test_slug_runner_smoke_gravity_and_pacemaker_follow():
    from viva_cpm_studies.dicty.savill_run import slug_summary
    r = run_condition("baseline", mcs=500, seed=1, gravity_onset=200, lateral_mcs=100,
                      lattice=(32, 32, 8), n_prestalk=3, n_prespore=12)
    assert r["gravity_onset"] == 200 and r["field_xy"].shape[0] == (500 - 200) // 4 + 1
    sl = slug_summary(r, settle=100)
    assert np.isfinite(sl["displacement"]["displacement"])
    assert len(sl["anterior_series"]) == len(r["steps"])
    assert sl["wave"]["direction"] in ("anterior_to_posterior", "posterior_to_anterior", "none")


def test_gravity_lateral_switch():
    from viva_cpm_studies.dicty.savill_aggregation import build_aggregation_scene, set_gravity
    w, ef, wc, ids = build_aggregation_scene(lattice=(32, 32, 8), n_prestalk=3, n_prespore=12)
    set_gravity(w, True, 2.0)
    set_gravity(w, True, 2.0, lateral=False)   # must not raise; -z only
    set_gravity(w, False)


def test_fall_index():
    st = np.arange(0, 100, 10)
    z = np.array([2, 5, 8, 9, 9, 7, 4, 2, 1, 1])
    assert M.fall_index(z, st, onset=30) == 6          # first < 6 at/after onset
    assert M.fall_index(z, st, onset=70) is None       # not tall at onset
    assert M.fall_index(np.full(10, 9), st, onset=30) is None   # never falls
