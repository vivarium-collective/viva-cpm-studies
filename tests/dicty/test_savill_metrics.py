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
    for f in (M.slug_stage_todo, M.group_vs_single_speed):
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
