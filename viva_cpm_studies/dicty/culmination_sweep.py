"""CRUX experiment for study #3: is there a gravity window where the periodic cAMP
waves are LOAD-BEARING for culmination?

Varies ONLY global culmination gravity; everything else is held exactly at commit
745b71f (adhesion J matrix, box nz=44, absolute ECM base anchor 0.75,
differentiation, pacemaker/chemotaxis). For g <= ECM_ANCHOR (0.75) the ECM base
anchor stays constant at 0.75 (``max(g, ECM_ANCHOR)`` in savill_culmination), so the
only thing changing across the grid is the uniform -z on every lineage.

Question: as g rises from 0, is there a g* where the no_wave arm FAILS to culminate
(spore stays low) while the waves arm still lifts the spore + makes the reverse
fountain? If yes -> waves do real chemotactic work. If both arms rise together at
low g and both fail together at high g (no window) -> the g=0 rise was surface
tension, an honest NEGATIVE on wave load-bearingness.

One process = one (g, seed, arm) cell, printed as a CSV line so a grid can be fanned
out in parallel:

  python -m viva_cpm_studies.dicty.culmination_sweep --g 0.2 --seed 1 --arm waves
"""
from __future__ import annotations

import argparse

from .culmination_run import run_culmination

# bounded durations for the sweep (collapse is <500 MCS, spore rise develops by
# ~3000 MCS, so culm 5000 is well past the decision point); mound 6000 as committed.
SWEEP_MOUND = 6000
SWEEP_CULM = 5000


def run_cell(g, seed, arm, *, mound=SWEEP_MOUND, culm=SWEEP_CULM):
    r = run_culmination(seed=seed, no_wave=(arm == "no_wave"), mound_mcs=mound,
                        culm_mcs=culm, gravity_strength=g)
    sz, f, geom = r["spore_z"], r["flow"], r["geom"]
    return {"g": g, "arm": arm, "seed": seed,
            "spore_z0": float(sz[0]), "spore_zf": float(sz[-1]),
            "spore_dz": float(sz[-1] - sz[0]), "spore_zmax": float(sz.max()),
            "stalk_vz": f["stalk_vz"], "spore_vz": f["spore_vz"],
            "reverse_fountain": f["reverse_fountain"],
            "stalk_len": geom["stalk_length"], "anchored": geom["anchored"]}


_COLS = ["g", "arm", "seed", "spore_z0", "spore_zf", "spore_dz", "spore_zmax",
         "stalk_vz", "spore_vz", "reverse_fountain", "stalk_len", "anchored"]


def _csv(row):
    return ",".join(str(row[c]) for c in _COLS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=["waves", "no_wave"], required=True)
    ap.add_argument("--mound", type=int, default=SWEEP_MOUND)
    ap.add_argument("--culm", type=int, default=SWEEP_CULM)
    ap.add_argument("--header", action="store_true")
    a = ap.parse_args(argv)
    if a.header:
        print(",".join(_COLS), flush=True)
    row = run_cell(a.g, a.seed, a.arm, mound=a.mound, culm=a.culm)
    print(_csv(row), flush=True)
    return row


if __name__ == "__main__":
    main()
