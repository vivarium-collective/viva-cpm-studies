"""M3 crux harness for the ``culmination-signal-gated`` study.

Study #3/#4 concluded a robust honest NEGATIVE: the culmination reverse fountain was
surface-tension ballooning, not wave-driven -- both the waves arm and the no-oscillation
control rose together at g=0 and collapsed together at g>0. Two mechanisms were missing
that the biology (and Marée) actually have:

  1. SIGNAL-GATED MOTILITY (M1/M2): a chemotactic Dictyostelium cell is only actively
     motile on the cAMP wavefront and is quiescent between waves. So the waves do real,
     intermittent mechanical work, rather than motility running continuously regardless
     of signal. (Mechanism justification: faithful to chemotactic-cell biology and to
     Marée's active-motility-via-signal; it reads ONLY local cAMP state and is identical
     in both arms -- the no-oscillation arm is static solely because it never has a
     wavefront, never via a branch on "is this the control". Honest negative remains a
     valid outcome.)
  2. CONFINEMENT (M2): culmination happens inside a secreted slime sheath, so prespore
     lift builds PRESSURE instead of ballooning freely. Here the sheath is an ACELLULAR
     ring of dedicated reserved cells that does not consume climbers (fixes 8891fb0).

This harness re-runs the gravity-window crux with BOTH folded in: mound (gating ON) ->
differentiate -> activate the acellular sheath -> culminate (gating ON, sheath ON), on
the self-organized medium, COM-relative. The decisive question is unchanged and
pre-registered: is there a gravity g where the waves arm reverse-fountains (both seeds)
while the no-oscillation control does not (both seeds, near-static)?

  python -m viva_cpm_studies.dicty.culmination_signal_gated_run --g 0.1 --seed 1 --arm waves
"""
from __future__ import annotations

import argparse

from .culmination_acellular_sheath import (SWEEP_CULM, SWEEP_MOUND,
                                           run_acellular_sheath_culmination)

# a lineage net-vertical displacement below this (|voxels| over the culm phase) counts as
# effectively static -- used only to CHARACTERISE the no-oscillation control, never to
# gate the waves arm.
STATIC_DZ = 2.0


def run_crux(gravity, arm, seed, *, mound_mcs=SWEEP_MOUND, culm_mcs=SWEEP_CULM):
    """One crux cell: self-organized mound with gating ON -> differentiate -> activate the
    acellular sheath -> culminate with gating ON and the sheath ON. COM-relative (all
    readouts are vertical-axis / lineage-relative). ``arm`` in {waves, no_osc}; no_osc sets
    the AUTO nucleus non-excitable (a_relay), the load-bearing no-oscillation control.

    Returns the per-cell ``culmination_flow`` (stalk_vz, spore_vz, reverse_fountain) plus a
    no-oscillation static check and the sheath/field diagnostics."""
    r = run_acellular_sheath_culmination(
        seed=seed, oscillate=(arm == "waves"), gravity_strength=gravity, sheath=True,
        mound_mcs=mound_mcs, culm_mcs=culm_mcs, signal_gated=True)
    fl = r["flow"]
    static = (abs(fl["stalk_dz"]) < STATIC_DZ) and (abs(fl["spore_dz"]) < STATIC_DZ)
    return {
        "g": float(gravity), "arm": arm, "seed": int(seed),
        "stalk_vz": round(fl["stalk_vz"], 3), "spore_vz": round(fl["spore_vz"], 3),
        "separation": round(fl["separation"], 3),
        "stalk_dz": round(fl["stalk_dz"], 2), "spore_dz": round(fl["spore_dz"], 2),
        "reverse_fountain": bool(fl["reverse_fountain"]),
        "no_osc_static": bool(static),                 # meaningful for arm == no_osc
        "stalk_len": round(r["geom"]["stalk_length"], 1),
        "anchored": bool(r["geom"]["anchored"]),
        "n_sheath": r["n_sheath"], "n_wall_ecm": r["n_wall_ecm"],
        "n_inner_spore": r["n_inner_spore"], "field_amp": round(r["field_amp"], 2),
        "axis_radius": round(r["axis_radius"], 2), "n_escaped": r["n_escaped"],
    }


def confinement_probe(gravity, seed, arm="waves", *, mound_mcs=SWEEP_MOUND,
                      culm_mcs=SWEEP_CULM):
    """Does the acellular sheath actually CONFINE the column? Run sheath ON vs OFF at the
    same (g, seed, arm) and compare the spore mass's axis-relative lateral spread and the
    escaped-cell count (spore cells outside the wall radius). A confining wall gives a
    NEGATIVE delta (sheath tighter / fewer escaped)."""
    out = {}
    for sheath in (False, True):
        r = run_acellular_sheath_culmination(
            seed=seed, oscillate=(arm == "waves"), gravity_strength=gravity,
            sheath=sheath, mound_mcs=mound_mcs, culm_mcs=culm_mcs, signal_gated=True)
        out["on" if sheath else "off"] = {
            "axis_radius": round(r["axis_radius"], 2), "n_escaped": r["n_escaped"],
            "n_inner_spore": r["n_inner_spore"], "field_amp": round(r["field_amp"], 2),
            "n_wall_ecm": r["n_wall_ecm"]}
    dr = out["on"]["axis_radius"] - out["off"]["axis_radius"]
    de = out["on"]["n_escaped"] - out["off"]["n_escaped"]
    out["delta_axis_radius"] = round(dr, 2)      # < 0 => sheath pulls the mass inward
    out["delta_escaped"] = de                    # < 0 => fewer cells escape the wall
    out["confines"] = bool(dr < -0.5 or de < 0)
    return out


_COLS = ["g", "arm", "seed", "stalk_vz", "spore_vz", "separation", "stalk_dz", "spore_dz",
         "reverse_fountain", "no_osc_static", "stalk_len", "anchored", "n_sheath",
         "n_wall_ecm", "n_inner_spore", "axis_radius", "n_escaped", "field_amp"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=["waves", "no_osc"], required=True)
    ap.add_argument("--mound", type=int, default=SWEEP_MOUND)
    ap.add_argument("--culm", type=int, default=SWEEP_CULM)
    ap.add_argument("--header", action="store_true")
    a = ap.parse_args(argv)
    if a.header:
        print(",".join(_COLS), flush=True)
    row = run_crux(a.g, a.arm, a.seed, mound_mcs=a.mound, culm_mcs=a.culm)
    print(",".join(str(row[c]) for c in _COLS), flush=True)
    return row


if __name__ == "__main__":
    main()
