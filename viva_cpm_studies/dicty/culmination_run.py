"""Culmination (reverse-fountain) feasibility probe (study #3 SPIKE).

Two stages on one world (no engine change):
  1. MOUND — reuse the Savill aggregation foundation (periodic cAMP waves +
     wavefront chemotaxis + differential adhesion) to pile a standing mound at the
     centre pacemaker (no gravity topple, so the axis stays vertical).
  2. CULMINATION — ``savill_culmination.differentiate`` re-types the cells (stalk /
     pathfinder / spore) and wires ECM; the apex pacemaker drives prespore UP while
     the differentiated prestalk column is (expected to be) squeezed DOWN. The
     ``no_wave`` arm clears the pacemaker — the paper's load-bearing control.

  python -m viva_cpm_studies.dicty.culmination_run [--seeds 1,2] [--mound 6000]
         [--culm 8000] [--movie] [--out DIR]

FEASIBILITY ONLY: nothing forces the stalk down; the counter-flow either emerges
or it does not, and a negative (with the broken link named) is a valid result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import savill_metrics as M
from .savill_aggregation import build_aggregation_scene, set_gravity
from .savill_culmination import (ECM, PATHFINDER, SPORE, SPORE_REFR, STALK,
                                 TYPE_NAMES as CULM_NAMES, differentiate)
from .savill_run import CONTRACT_PERIOD, SAMPLE_EVERY

MOUND_MCS = 6000      # aggregation -> standing mound (no gravity; vertical axis)
CULM_MCS = 8000       # culmination phase
# UNIFORM gentle ground-holding gravity for the culmination phase (the slug stage's
# 2.0 was a toppling force). It is the SAME -z on every lineage, so it cannot by
# itself make the stalk fall and the spores rise -- the stalk-down/spore-up
# asymmetry must come from chemotaxis (spore up) + volume exclusion (stalk down),
# not from this term. ECM gets an extra anchoring multiple (savill_culmination).
CULM_GRAVITY = 1.0
MOVIE_EVERY = SAMPLE_EVERY * 5


def _vertical_frame(world, ef, k, cy):
    """An x-z vertical slice (through y=cy) as a flipbook frame: dims [nx, nz, 1],
    so the rendered image rows = z (height) and cols = x -> shows the fountain."""
    nx, ny, nz = world.dims()
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)[:, cy, :]      # (nz, nx)
    fld = np.asarray(world.field_conc(ef.field_idx)).reshape(nz, ny, nx)[:, cy, :]
    return {"dims": [nx, nz, 1], "labels": [int(v) for v in owner.ravel()],
            "cell_types": list(world.cell_types()), "step": k,
            "field": [float(v) for v in fld.ravel()]}


def run_culmination(*, seed=1, no_wave=False, mound_mcs=MOUND_MCS, culm_mcs=CULM_MCS,
                    gravity_strength=CULM_GRAVITY, movie_frames=None):
    """Build a mound then culminate; return coms over the CULMINATION phase, the
    lineage id lists, and the flow + geometry metrics. ``movie_frames`` (a list) is
    appended x-z vertical-slice frames when given (baseline only, by the caller)."""
    # stage 1: mound. Fixed centre pacemaker (follow_after=None), waves on, no gravity.
    w, ef, chem, ids = build_aggregation_scene(seed=seed, period=CONTRACT_PERIOD,
                                               gated=True, pace=True, follow_after=None)
    cx, cy = chem.centre
    for _ in range(mound_mcs):
        chem.step()
    # stage 2: differentiate + culminate
    drv = differentiate(w, ef, ids, gravity_strength=gravity_strength,
                        pace=(not no_wave), period=CONTRACT_PERIOD, gated=True)
    # ground-holding gravity for the already-differentiated types is set inside
    # differentiate(); keep the body on the substratum (anchoring emerges with ECM).
    coms, steps = [], []
    for k in range(culm_mcs + 1):
        if k % SAMPLE_EVERY == 0:
            coms.append(np.asarray(w.cell_coms(), dtype=float))
            steps.append(k)
        if movie_frames is not None and k % MOVIE_EVERY == 0:
            movie_frames.append(_vertical_frame(w, ef, k, int(round(cy))))
        if k < culm_mcs:
            drv.step()
    coms = np.stack(coms)
    steps = np.array(steps)
    stalk_ids = list(drv.stalk_ids)       # prestalk-derived (stalk + pathfinder + ECM)
    spore_ids = list(drv.spore_ids)       # prespore-derived
    flow = M.culmination_flow(coms, steps, stalk_ids, spore_ids)
    geom = M.stalk_geometry(coms, stalk_ids, spore_ids)
    return {"coms": coms, "steps": steps, "stalk_ids": np.array(stalk_ids),
            "spore_ids": np.array(spore_ids), "ecm_ids": np.array(drv.ecm_ids),
            "seed": seed, "no_wave": no_wave, "flow": flow, "geom": geom,
            "centre": np.array([cx, cy]), "dims": np.array(w.dims())}


def _report_line(tag, r):
    f, g = r["flow"], r["geom"]
    return (f"[{tag} s{r['seed']}] stalk_vz {f['stalk_vz']:+.3f} spore_vz "
            f"{f['spore_vz']:+.3f} (sep {f['separation']:+.3f}) | reverse_fountain "
            f"{f['reverse_fountain']} | stalk_len {g['stalk_length']:.1f} base_z "
            f"{g['stalk_base_z']:.1f} anchored {g['anchored']} | head/stalk width "
            f"{g['head_stalk_width_ratio']:.2f} ({g['head_width']:.1f}/{g['stalk_width']:.1f}) "
            f"| ECM {len(r['ecm_ids'])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--mound", type=int, default=MOUND_MCS)
    ap.add_argument("--culm", type=int, default=CULM_MCS)
    ap.add_argument("--movie", action="store_true")
    ap.add_argument("--out", default="workspace/foundation_movie")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in seeds:
        frames = [] if (a.movie and seed == seeds[0]) else None
        rb = run_culmination(seed=seed, no_wave=False, mound_mcs=a.mound,
                             culm_mcs=a.culm, movie_frames=frames)
        rn = run_culmination(seed=seed, no_wave=True, mound_mcs=a.mound, culm_mcs=a.culm)
        print(_report_line("baseline", rb), flush=True)
        print(_report_line("no_wave ", rn), flush=True)
        lines += [rb, rn]
        if frames:
            from viva_cpm.viz import cpm_flipbook
            names = {1: "autocycling", STALK: CULM_NAMES[STALK], SPORE: CULM_NAMES[SPORE],
                     SPORE_REFR: CULM_NAMES[SPORE_REFR], PATHFINDER: CULM_NAMES[PATHFINDER],
                     ECM: CULM_NAMES[ECM]}
            fb = cpm_flipbook(frames, type_names=names, grid_resolution_um=5.0,
                              title="Dicty culmination SPIKE (x-z vertical slice; stalk down / spore up)",
                              time_label=lambda fr: f"MCS {fr['step']}", slider_prefix="",
                              field_cmap="magma", field_label="cAMP (model units)", max_frames=40)
            p = out / "culmination.html"
            p.write_text(fb.to_html())
            print("movie:", p.resolve(), flush=True)
    return lines


if __name__ == "__main__":
    main()
