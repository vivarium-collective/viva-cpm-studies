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
                                 aggregation_metrics, build_aggregation_scene,
                                 set_gravity)

CONDITIONS = {"baseline": dict(gated=True, pace=True),
              "no_wave": dict(gated=True, pace=False),
              "ungated": dict(gated=False, pace=True)}
# Declared change vs the spike (600): at 0.3 s/MCS the contract wave-period band is
# 5.3-8.9 min = 1060-1780 MCS; 1200 MCS (6.0 min) is inside it and still aggregates.
CONTRACT_PERIOD = 1200
# SLUG STAGE (declared parameters; provenance: theory/us -- the paper switches gravity
# on 'after 25 waves' ~177 min at 832 cells; the ~1/3-scale box has formed its mound
# (centre occupancy plateau, z-extent ~9) after ~5 waves, so gravity is switched on at
# GRAVITY_ONSET MCS = 6.7 waves, after the occupancy plateau of the 6000-MCS runs).
GRAVITY_ONSET = 8000
LATERAL_MCS = 1000          # duration of the -y (topple) component; -z stays on after
GRAVITY_STRENGTH = 2.0      # external force per axis (-y,-z): 45-degree bias, as paper
SLUG_MCS = 16000            # total run: aggregation + fall + slug
FIELD_XY_EVERY = 4          # MCS between z-max cAMP maps in the slug phase
SAMPLE_EVERY = 20   # MCS between coms/volume samples
FIELD_EVERY = 4     # MCS between centre-cAMP samples


def run_condition(name, *, mcs=6000, seed=1, frames_fn=None, gravity_onset=None,
                  gravity_strength=GRAVITY_STRENGTH, lateral_mcs=LATERAL_MCS, **scene_kw):
    """Run one condition; returns dict of arrays (see module doc) + extras.
    ``frames_fn(world, step, ef)`` is called every SAMPLE_EVERY*? steps if given
    (movie capture hook, called every ``frame_every`` handled by caller)."""
    kw = dict(CONDITIONS[name], period=CONTRACT_PERIOD, follow_after=gravity_onset)
    kw.update(scene_kw)
    w, ef, wc, ids = build_aggregation_scene(seed=seed, **kw)
    cx, cy = wc.centre
    site = ef.site(int(cx), int(cy), 0)
    coms, vols, steps, fld, zext = [], [], [], [], []
    fxy, fxy_steps = [], []
    nx, ny, nz = w.dims()
    for k in range(mcs + 1):
        if gravity_onset is not None and k == gravity_onset:
            set_gravity(w, True, gravity_strength)
        if (gravity_onset is not None and lateral_mcs is not None
                and k == gravity_onset + lateral_mcs):
            set_gravity(w, True, gravity_strength, lateral=False)
        if gravity_onset is not None and k >= gravity_onset and k % FIELD_XY_EVERY == 0:
            c = np.asarray(w.field_conc(ef.field_idx)).reshape(nz, ny, nx)
            fxy.append(c.max(axis=0).astype(np.float16)); fxy_steps.append(k)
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
            "zextent": np.array(zext), "seed": seed, "mcs": mcs, "dims": np.array(w.dims()),
            "gravity_onset": -1 if gravity_onset is None else gravity_onset,
            "gravity_strength": gravity_strength,
            "lateral_mcs": -1 if lateral_mcs is None else lateral_mcs,
            "field_xy": np.stack(fxy) if fxy else np.zeros((0, ny, nx), np.float16),
            "field_xy_steps": np.array(fxy_steps, dtype=int)}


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


SLUG_SETTLE = 3000   # MCS after gravity onset before the slug phase starts (fall done)


def slug_summary(r, settle=SLUG_SETTLE):
    """Slug-stage observables of one run (needs gravity_onset >= 0).

    Slug phase = samples from ``gravity_onset + settle`` MCS to the end (DECLARED)."""
    steps, coms, types = r["steps"], r["coms"], r["types"]
    onset = int(r["gravity_onset"])
    start = int(np.searchsorted(steps, onset + settle))
    disp = M.slug_com_displacement(coms, types, start)
    anterior = M.slug_anterior_fraction(coms, types, start)
    rho, first, last = M.monotone_rise(anterior)
    wave = M.wave_axis_direction(r["field_xy"], r["field_xy_steps"], coms, steps, types, start)
    return {"onset": onset, "start_sample": start, "start_mcs": int(steps[start]),
            "displacement": disp, "elongation": M.slug_elongation(coms, types, start),
            "anterior_series": anterior, "anterior_rho_first_last": (rho, first, last),
            "wave": wave,
            # streams/mound are detected on the AGGREGATION stage only (samples before
            # the gravity onset); after the fall the centre-column measures are moot.
            "stages": {**M.developmental_stages(coms[:int(np.searchsorted(steps, onset))], types,
                                                r["centre"], zextent=r["zextent"][:int(np.searchsorted(steps, onset))]),
                       "fall": M.fall_index(r["zextent"], steps, onset),
                       "slug": start},
            "anterior_null": M.slug_anterior_null(coms, types, start),
            "tip": M.tip_sorting(coms, types, tuple(r["centre"]))}


def truncate(r, mcs):
    """The run restricted to samples with step <= mcs (aggregation-stage regression)."""
    n = int(np.searchsorted(r["steps"], mcs, side="right"))
    q = dict(r)
    for k in ("coms", "volumes", "steps", "zextent"):
        q[k] = r[k][:n]
    q["field_centre"] = r["field_centre"][: mcs // FIELD_EVERY + 1]
    return q


def _slice_frame(w, k, ef, z):
    nx, ny, nz = w.dims()
    lab = np.asarray(w.snapshot()).reshape(nz, ny, nx)[z]
    c = np.asarray(w.field_conc(ef.field_idx)).reshape(nz, ny, nx)[z]
    return {"dims": [nx, ny, 1], "labels": [int(v) for v in lab.ravel()],
            "cell_types": list(w.cell_types()), "step": k,
            "field": [float(v) for v in c.ravel()]}


def main_slug(a):
    """Slug-stage runs (all 3 conditions, gravity on after GRAVITY_ONSET) + movie."""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name in CONDITIONS:
        frames = []
        fn = None
        if name == "baseline" and a.movie:
            fn = lambda w, k, ef: frames.append(_slice_frame(w, k, ef, a.movie_z)) \
                if k % (SAMPLE_EVERY * 5) == 0 else None
        r = run_condition(name, mcs=a.mcs, seed=a.seed, frames_fn=fn,
                          gravity_onset=a.onset, gravity_strength=a.strength,
                          lateral_mcs=a.lateral)
        np.savez_compressed(out / f"slug_{name}_s{a.seed}.npz", **r)
        s6 = summarise(truncate(r, 6000))
        print(f"[{name}] (aggregation stage, first 6000 MCS) occupancy {s6['occ'][0]:.3f}->"
              f"{s6['occ'][1]:.3f} (gain {s6['occ'][2]:+.3f}) period {s6['wave_period_min']:.2f} min "
              f"vol {s6['mean_vol_frac']:.2f}V", flush=True)
        if name == "baseline":
            sl = slug_summary(r)
            d = sl["displacement"]
            print(f"  slug: start MCS {sl['start_mcs']} disp {d['displacement']:.1f} vox dir "
                  f"{np.round(d['direction'][:2], 2)} straight {d['straightness']:.2f} | "
                  f"anterior {sl['anterior_rho_first_last']} | wave {sl['wave']['direction']} "
                  f"lag {sl['wave']['mean_lag_mcs']:.0f} n {sl['wave']['n_waves']}", flush=True)
        if frames:
            from viva_cpm.viz import cpm_flipbook
            fb = cpm_flipbook(frames, type_names={1: "autocycling", 2: "prestalk", 3: "prespore",
                                                  4: "prestalk (gate off)", 5: "prespore (gate off)"},
                              grid_resolution_um=5.0, title=f"Savill 1997 slug stage (z={a.movie_z} slice; "
                              f"gravity on at MCS {a.onset})",
                              time_label=lambda f: f"MCS {f['step']}", slider_prefix="",
                              field_cmap="magma", field_label="cAMP (model units)", max_frames=60)
            Path(a.movie).write_text(fb.to_html())
            print("movie:", Path(a.movie).resolve())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcs", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--period", type=int, default=None)
    ap.add_argument("--out", default="workspace/foundation_movie/savill_runs")
    ap.add_argument("--movie", default=None)
    ap.add_argument("--slug", action="store_true", help="slug-stage run (gravity on)")
    ap.add_argument("--onset", type=int, default=GRAVITY_ONSET)
    ap.add_argument("--strength", type=float, default=GRAVITY_STRENGTH)
    ap.add_argument("--lateral", type=int, default=LATERAL_MCS)
    ap.add_argument("--movie-z", dest="movie_z", type=int, default=2)
    a = ap.parse_args(argv)
    if a.slug:
        a.mcs = SLUG_MCS if a.mcs == 6000 else a.mcs
        a.movie = a.movie or "workspace/foundation_movie/savill_slug.html"
        return main_slug(a)
    a.movie = a.movie or "workspace/foundation_movie/savill_contract.html"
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
