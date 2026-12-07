import numpy as np

from viva_cpm_studies.dicty.savill_aggregation import (
    AUTO, PRESPORE, PRESTALK, aggregation_metrics, build_aggregation_scene,
    set_gravity)

SMALL = dict(lattice=(32, 32, 8), n_prestalk=3, n_prespore=12)


def test_scene_valid():
    w, ef, wc, ids = build_aggregation_scene(**SMALL)
    assert w.dims() == (32, 32, 8)
    assert len(ids[AUTO]) == 4 and len(ids[PRESTALK]) == 3 and len(ids[PRESPORE]) == 12
    types = w.cell_types()
    assert all(types[i] == AUTO for i in ids[AUTO])
    assert ef.field_idx is not None and len(ef._pacemakers) > 0


def test_step_and_centre_density_nondecreasing():
    # default (reduced) lattice; baseline taken after 100 MCS so the seeded
    # blocks have relaxed to their equilibrium volume (t=0 density is inflated)
    w, ef, wc, ids = build_aggregation_scene(seed=1)
    for _ in range(100):
        wc.step()
    m0 = aggregation_metrics(w, ids, wc.centre)
    for _ in range(500):
        wc.step()
    m1 = aggregation_metrics(w, ids, wc.centre)
    assert m1["core_density"] >= m0["core_density"]
    assert np.isfinite(m1["mean_dist"])
    set_gravity(w, True)
    wc.step()
