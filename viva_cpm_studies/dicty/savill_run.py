"""Three-condition runner for the Savill 1997 aggregation contract.

Conditions: baseline (gated chemotaxis + pacemaker waves), no_wave (pacemaker
off; the field stays at rest), ungated (waves on, chemotaxis gate off: cells
always responsive). Records coms/types/volumes/centre cAMP to ``<out>/<cond>.npz``.

  python -m viva_cpm_studies.dicty.savill_run [--mcs 6000] [--seed 1] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import savill_metrics as M
from .savill_aggregation import (AUTO, PRESPORE, PRESTALK, V_TARGET,
                                 aggregation_metrics, build_aggregation_scene)

CONDITIONS = {"baseline": dict(gated=True, pace=True),
              "no_wave": dict(gated=True, pace=False),
              "ungated": dict(gated=False, pace=True)}
# Declared change vs the spike (600): at 0.3 s/MCS the contract wave-period band is
# 5.3-8.9 min = 1060-1780 MCS; 1200 MCS (6.0 min) is inside it and still aggregates.
CONTRACT_PERIOD = 1200
SAMPLE_EVERY = 20   # MCS between coms/volume samples
FIELD_EVERY = 4     # MCS between centre-cAMP samples


def run_condition(name, *, mcs=6000, seed=1, frames_fn=None, **scene_kw):
    """Run one condition; returns dict of arrays (see module doc) + extras.
    ``frames_fn(world, step, ef)`` is called every SAMPLE_EVERY*? steps if given
    (movie capture hook, called every ``frame_every`` handled by caller)."""
    kw = dict(CONDITIONS[name], period=CONTRACT_PERIOD); kw.update(scene_kw)
    w, ef, wc, ids = build_aggregation_scene(seed=seed, **kw)
    cx, cy = wc.centre
    site = ef.site(int(cx), int(cy), 0)
    coms, vols, steps, fld, zext = [], [], [], [], []
    for k in range(mcs + 1):
        if k % FIELD_EVERY == 0:
            fld.append(float(np.asarray(w.field_conc(ef.field_idx))[site]))
        if k % SAMPLE_EVERY == 0:
            coms.append(np.asarray(w.cell_coms(), dtype=float))
            vols.append(np.asarray(w.cell_volumes(), dtype=float))
            zext.append(aggregation_metrics(w, ids, wc.centre)["core_zextent"])
            steps.append(k)
            if frames_fn is not None:
                frames_fn(w, k, ef)
        if k < mcs:
            wc.step()
    # kind per cell id (responsive code; twins collapse to their kind)
    types = np.zeros(len(coms[0]), dtype=int)
    for t, lst in ids.items():
        types[lst] = t
    return {"coms": np.stack(coms), "volumes": np.stack(vols), "steps": np.array(steps),
            "types": types, "field_centre": np.array(fld), "centre": np.array(wc.centre),
            "zextent": np.array(zext), "seed": seed, "mcs": mcs, "dims": np.array(w.dims())}


def summarise(r):
    prog = M.aggregation_progress(r["coms"], r["centre"], r["types"])
    d0, d1, dd = M.edge_gain(prog["mean_dist"])
    o0, o1, do = M.edge_gain(prog["core_occupancy"])
    return {"dist": (d0, d1, dd), "occ": (o0, o1, do),
            "zextent": M.edge_gain(r["zextent"])[:2],
            "wave_period_min": M.camp_wave_period(r["field_centre"], tuple(r["dims"]),
                                                 r["centre"], sample_every=FIELD_EVERY),
            "mean_vol_frac": M.mean_cell_volume(r["volumes"], V_TARGET, r["types"],
                                                burn_in=len(r["steps"]) // 5),
            "composition": M.initial_composition(r["types"]),
            "prestalk_anterior": M.edge_gain(
                M.prestalk_anterior_fraction(r["coms"], r["types"], 2,
                                             centre_xy=tuple(r["centre"])))[:2],
            "stages": M.developmental_stages(r["coms"], r["types"], r["centre"],
                                             zextent=r["zextent"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcs", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--period", type=int, default=None)
    ap.add_argument("--out", default="workspace/foundation_movie/savill_runs")
    ap.add_argument("--movie", default="workspace/foundation_movie/savill_contract.html")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    extra = {} if a.period is None else {"period": a.period}
    summ = {}
    for name in CONDITIONS:
        frames = []
        fn = None
        if name == "baseline" and a.movie:
            from viva_cpm.viz.flipbook import _frame
            fn = lambda w, k, ef: frames.append(_frame(w, k, lambda ww: ww.field_conc(ef.field_idx)))
        r = run_condition(name, mcs=a.mcs, seed=a.seed, frames_fn=fn, **extra)
        np.savez_compressed(out / f"{name}.npz", **r)
        summ[name] = s = summarise(r)
        print(f"[{name}] mean_dist {s['dist'][0]:.2f}->{s['dist'][1]:.2f} | core occupancy "
              f"{s['occ'][0]:.3f}->{s['occ'][1]:.3f} (gain {s['occ'][2]:+.3f}) | zext "
              f"{s['zextent'][0]:.1f}->{s['zextent'][1]:.1f} | period {s['wave_period_min']:.2f} min "
              f"| vol {s['mean_vol_frac']:.2f}V | prestalk-anterior {s['prestalk_anterior'][0]:.2f}->"
              f"{s['prestalk_anterior'][1]:.2f} | stages {s['stages']}", flush=True)
        if frames:
            from viva_cpm.viz import cpm_flipbook
            fb = cpm_flipbook(frames, type_names={1: "autocycling", 2: "prestalk", 3: "prespore",
                                                  4: "prestalk (gate off)", 5: "prespore (gate off)"},
                              grid_resolution_um=5.0, title="Savill 1997 aggregation: contract baseline",
                              time_label=lambda f: f"MCS {f['step']}", slider_prefix="",
                              field_cmap="magma", field_label="cAMP (model units)", max_frames=28)
            Path(a.movie).write_text(fb.to_html())
            print("movie:", Path(a.movie).resolve())
    b = summ["baseline"]["occ"][2]
    print(f"occupancy gain: baseline {b:+.3f} | no_wave {summ['no_wave']['occ'][2]:+.3f} "
          f"| ungated {summ['ungated']['occ'][2]:+.3f}")
    return summ


if __name__ == "__main__":
    main()
