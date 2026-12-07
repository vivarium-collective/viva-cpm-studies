"""Phototaxis feasibility spike: lit vs dark slug (Maree, Panfilov & Hogeweg 1999).

Reuses the Savill slug stage (``build_aggregation_scene`` + gravity onset) and,
for the ``lit`` condition, switches on the optical-lens light->cAMP coupling at
slug onset (``_Chemotaxis.enable_light`` -> ``phototaxis_optics.focused_light`` ->
``ExcitableField.set_light_a``). The ``dark`` control runs the identical slug with
no light. The question: does the slug's net heading bend TOWARD the lateral light
(+x) in ``lit`` while staying ~straight in ``dark``, and does the focused light
peak on the slug's DISTAL edge?

  python -m viva_cpm_studies.dicty.phototaxis_run [--mcs 16000] [--seed 1]
      [--coupling 0.1] [--out DIR] [--movie]

SPIKE PARAMETERS (declared, NOT tuned to force a turn):
  coupling 0.1 = a_relay: the focal peak (normalised to 1) can at most double the
    local excitability a; it tapers to 0 away from the focus. One defensible value,
    reported as-is -- a negative result at this coupling is a valid spike outcome.
  light on from gravity_onset + SLUG_SETTLE (the slug exists and is crawling).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import savill_metrics as M
from .phototaxis_optics import focused_light, occupied_mask
from .savill_aggregation import build_aggregation_scene, set_gravity
from .savill_run import (CONTRACT_PERIOD, FIELD_EVERY, GRAVITY_ONSET,
                         GRAVITY_STRENGTH, LATERAL_MCS, SAMPLE_EVERY, SLUG_MCS,
                         SLUG_SETTLE, _slice_frame)

LIGHT_DIR = (1.0, 0.0, 0.0)     # lateral beam along +x (distal edge = far +x side)
COUPLING = 0.1                  # excitability gain at the focal peak (= a_relay)
LIGHT_EVERY = 10                # MCS between optics recomputes (slug moves slowly)
SNAP_EVERY = 1000               # MCS between focused-light + mask snapshots


def run_phototaxis(condition, *, seed=1, mcs=SLUG_MCS, gravity_onset=GRAVITY_ONSET,
                   gravity_strength=GRAVITY_STRENGTH, lateral_mcs=LATERAL_MCS,
                   light_onset=None, coupling=COUPLING, light_dir=LIGHT_DIR,
                   light_every=LIGHT_EVERY, topple_dir=(1.0, 0.0), frames_fn=None):
    """Run one condition ('lit' | 'dark'); returns a dict of arrays.

    Identical slug stage for both; 'lit' enables the optical-lens coupling at
    ``light_onset`` (default gravity_onset + SLUG_SETTLE)."""
    if condition not in ("lit", "dark"):
        raise ValueError("condition must be 'lit' or 'dark'")
    w, ef, chem, ids = build_aggregation_scene(
        seed=seed, gated=True, pace=True, period=CONTRACT_PERIOD,
        follow_after=gravity_onset)
    light_onset = (gravity_onset + SLUG_SETTLE) if light_onset is None else int(light_onset)
    if condition == "lit":
        chem.enable_light(coupling=coupling, direction=light_dir,
                          onset=light_onset, every=light_every)
    nx, ny, nz = w.dims()
    coms, vols, steps, zext = [], [], [], []
    light_snaps, mask_snaps, snap_steps = [], [], []
    camp_distal, camp_proximal, camp_steps = [], [], []   # middle-link: cAMP by +x region
    ldx = np.asarray(light_dir, float)[0]                 # +x (or -x) axial sign
    from .savill_aggregation import aggregation_metrics

    def _record_camp():
        """Mean activator c over the body's DISTAL (far-from-source) and PROXIMAL
        thirds along the beam axis, at the current MCS (slug phase only)."""
        owner = np.asarray(w.snapshot()).reshape(nz, ny, nx)
        c = np.asarray(w.field_conc(ef.field_idx)).reshape(nz, ny, nx)
        zz, yy, xx = np.nonzero(owner > 0)
        if len(xx) < 6:
            return
        s = xx * ldx                       # axial coord toward the source-far side
        lo, hi = np.quantile(s, 1 / 3), np.quantile(s, 2 / 3)
        dist = s >= hi                     # distal third (where the lens focuses)
        prox = s <= lo                     # proximal third (near the source)
        camp_distal.append(float(c[zz[dist], yy[dist], xx[dist]].mean()) if dist.any() else np.nan)
        camp_proximal.append(float(c[zz[prox], yy[prox], xx[prox]].mean()) if prox.any() else np.nan)
        camp_steps.append(k)
    for k in range(mcs + 1):
        if gravity_onset is not None and k == gravity_onset:
            set_gravity(w, True, gravity_strength, lateral_dir=topple_dir)
        if (gravity_onset is not None and lateral_mcs is not None
                and k == gravity_onset + lateral_mcs):
            set_gravity(w, True, gravity_strength, lateral=False, lateral_dir=topple_dir)
        if k % SAMPLE_EVERY == 0:
            coms.append(np.asarray(w.cell_coms(), dtype=float))
            vols.append(np.asarray(w.cell_volumes(), dtype=float))
            zext.append(aggregation_metrics(w, ids, chem.centre)["core_zextent"])
            steps.append(k)
            if k >= light_onset:
                _record_camp()
            if frames_fn is not None:
                frames_fn(w, k, ef)
        # focused-light + body snapshots over the slug phase (optics is geometry-
        # only, so recorded for BOTH conditions to check the distal focus honestly)
        if k >= light_onset and (k - light_onset) % SNAP_EVERY == 0:
            mask = occupied_mask(w)
            light_snaps.append(focused_light(mask, light_dir).astype(np.float16))
            mask_snaps.append(mask)
            snap_steps.append(k)
        if k < mcs:
            chem.step()
    types = np.zeros(len(coms[0]), dtype=int)
    for t, lst in ids.items():
        types[lst] = t
    return {"condition": condition, "coms": np.stack(coms), "volumes": np.stack(vols),
            "steps": np.array(steps), "types": types, "centre": np.array(chem.centre),
            "zextent": np.array(zext), "seed": seed, "mcs": mcs,
            "dims": np.array(w.dims()), "gravity_onset": gravity_onset,
            "light_onset": light_onset, "coupling": float(coupling),
            "light_dir": np.array(light_dir, float), "topple_dir": np.array(topple_dir, float),
            "light_snaps": np.stack(light_snaps) if light_snaps else np.zeros((0, nz, ny, nx), np.float16),
            "mask_snaps": np.stack(mask_snaps) if mask_snaps else np.zeros((0, nz, ny, nx), bool),
            "snap_steps": np.array(snap_steps, dtype=int),
            "camp_distal": np.array(camp_distal), "camp_proximal": np.array(camp_proximal),
            "camp_steps": np.array(camp_steps, dtype=int)}


def phototaxis_summary(r):
    """Heading / turn-toward-light + distal-focus profile for one run."""
    steps, coms, types = r["steps"], r["coms"], r["types"]
    onset = int(r["light_onset"])
    start = int(np.searchsorted(steps, onset))
    ld = tuple(r["light_dir"][:2])
    turn = M.slug_heading_turn(coms, types, start, ld)
    # distal-focus profile AVERAGED over all slug-phase snapshots (robust to the
    # slug's orientation at any single frame)
    profs = [M.light_distal_profile(np.asarray(ls, float), ms, ld)
             for ls, ms in zip(r["light_snaps"], r["mask_snaps"])]
    profs = [p for p in profs if p["n_lit"] > 0 and np.isfinite(p["com_frac"])]
    if profs:
        prof = {"com_frac": float(np.mean([p["com_frac"] for p in profs])),
                "distal_half_frac": float(np.mean([p["distal_half_frac"] for p in profs])),
                "peak_frac": float(np.mean([p["peak_frac"] for p in profs])),
                "n_lit": float(np.mean([p["n_lit"] for p in profs])),
                "n_frames": len(profs)}
    else:
        prof = {"com_frac": float("nan"), "distal_half_frac": float("nan"),
                "peak_frac": float("nan"), "n_lit": 0, "n_frames": 0}
    mid = M.distal_proximal_speedup(r["camp_distal"], r["camp_proximal"], r["camp_steps"])
    disp = M.slug_com_displacement(coms, types, start)
    return {"onset": onset, "start_sample": start, "start_mcs": int(steps[start]),
            "heading_turn": turn, "displacement": disp,
            "distal_profile": prof, "middle_link": mid}


def _fmt(s):
    t = s["heading_turn"]
    d = s["displacement"]
    p = s["distal_profile"]
    m = s["middle_link"]
    return (f"  heading {np.round(t['net_heading'], 2)} angle_to_light "
            f"{t['net_angle_to_light_deg']:.1f}deg | turn_toward_light "
            f"{t['turn_toward_light_deg']:+.1f}deg (signed {t['turn_signed_deg']:+.1f}) | "
            f"disp {d['displacement']:.1f}vox straight {d['straightness']:.2f}\n"
            f"  distal-focus(avg {p['n_frames']}f): com_frac {p['com_frac']:.2f} "
            f"distal_half {p['distal_half_frac']:.2f} n_lit {p['n_lit']:.0f} (0=proximal,1=distal)\n"
            f"  middle-link cAMP: distal firing {m['distal']['firing_rate']:.3f}/kMCS "
            f"proximal {m['proximal']['firing_rate']:.3f}/kMCS  ratio {m['firing_rate_ratio']:.2f} "
            f"| mean_act delta {m['mean_activity_delta']:+.4f} | phase_lag {m['phase_lag_mcs']:+.0f}MCS "
            f"(neg=distal leads)")


# Experiment conditions: the slug topples/elongates along +x (the beam axis) so
# the lens has a distal EDGE to focus on. 'lit' = beam from -x (focus on +x distal
# leading edge); 'lit_rev' = beam reversed (-x, focus on the -x trailing edge) as a
# directional control; 'dark' = no light. Net +x migration is the phototaxis readout.
EXP_CONDS = {"dark": ("dark", (1.0, 0.0, 0.0)),
             "lit": ("lit", (1.0, 0.0, 0.0)),
             "lit_rev": ("lit", (-1.0, 0.0, 0.0))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcs", type=int, default=13000)
    ap.add_argument("--seeds", default="1", help="comma-separated seeds")
    ap.add_argument("--coupling", type=float, default=0.2)
    ap.add_argument("--onset", type=int, default=6000)
    ap.add_argument("--light-onset", dest="light_onset", type=int, default=9000)
    ap.add_argument("--conds", default="dark,lit,lit_rev")
    ap.add_argument("--out", default="workspace/foundation_movie/phototaxis_runs")
    ap.add_argument("--movie", action="store_true")
    ap.add_argument("--movie-z", dest="movie_z", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    conds = [c for c in a.conds.split(",")]
    rows = []
    for seed in seeds:
        for cond in conds:
            base, ldir = EXP_CONDS[cond]
            frames = []
            fn = None
            if cond == "lit" and a.movie and seed == seeds[0]:
                fn = lambda w, k, ef: frames.append(_slice_frame(w, k, ef, a.movie_z)) \
                    if k % (SAMPLE_EVERY * 5) == 0 else None
            r = run_phototaxis(base, seed=seed, mcs=a.mcs, gravity_onset=a.onset,
                               light_onset=a.light_onset, coupling=a.coupling,
                               light_dir=ldir, topple_dir=(1.0, 0.0), frames_fn=fn)
            np.savez_compressed(out / f"exp_{cond}_s{seed}.npz",
                                **{k: v for k, v in r.items() if k != "condition"})
            s = phototaxis_summary(r)
            net_x = s["displacement"]["net_xy"][0]           # +x axial migration
            rows.append((seed, cond, net_x, s))
            print(f"[{cond} seed {seed}] slug onset MCS {s['start_mcs']}  "
                  f"net +x migration {net_x:+.2f} vox", flush=True)
            print(_fmt(s), flush=True)
            if frames and a.movie:
                from viva_cpm.viz import cpm_flipbook
                fb = cpm_flipbook(frames, type_names={1: "autocycling", 2: "prestalk",
                                  3: "prespore", 4: "prestalk (gate off)", 5: "prespore (gate off)"},
                                  grid_resolution_um=5.0,
                                  title=f"Dicty phototaxis spike: LIT slug (z={a.movie_z}; beam +x; "
                                  f"coupling {a.coupling})",
                                  time_label=lambda f: f"MCS {f['step']}", slider_prefix="",
                                  field_cmap="magma", field_label="cAMP (model units)", max_frames=60)
                mp = out / f"phototaxis_lit_s{seed}.html"
                mp.write_text(fb.to_html())
                print("movie:", mp.resolve(), flush=True)
    print("\n=== NET +x MIGRATION (vox) by condition (beam +x; positive = toward +x) ===", flush=True)
    for cond in conds:
        xs = [nx for (sd, cn, nx, s) in rows if cn == cond]
        print(f"  {cond:8s} seeds {[round(x,2) for x in xs]}  mean {np.mean(xs):+.2f}", flush=True)
    print("=== MIDDLE-LINK cAMP distal/proximal firing-rate ratio (>1 = distal faster) ===", flush=True)
    for cond in conds:
        rr = [s["middle_link"]["firing_rate_ratio"] for (sd, cn, nx, s) in rows if cn == cond]
        print(f"  {cond:8s} seeds {[round(x,2) for x in rr]}", flush=True)
    return rows


if __name__ == "__main__":
    main()
