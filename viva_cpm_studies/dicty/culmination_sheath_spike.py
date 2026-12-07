"""THROWAWAY CONFIRMATION SPIKE — does a confining ECM slime SHEATH flip the
culmination reverse-fountain from surface-tension-driven to WAVE-driven?

Context. On the self-organized medium (2f2e2d2) the culmination crux was NEGATIVE:
the reverse fountain was surface-tension ballooning, not wave-driven, and showed no
wave-dependence. HYPOTHESIS tested here: that tissue was UNCONFINED, so wave-driven
upward chemotaxis of prespore just rearranges/balloons freely and builds no pressure.
Marée & Hogeweg culmination happens inside a secreted slime SHEATH that encloses the
mound into a near-incompressible body, so prespore lift should generate PRESSURE that
squeezes the prestalk stalk DOWN (the fountain). Test whether confinement flips the
behaviour to WAVE-DEPENDENT.

HOW THE SHEATH IS ADDED (spike constraint, documented honestly). The self-organized
excitable field only oscillates in a single CONTINUOUS world that is never reset:
rebuilding the world (``seed_from_labels``) to inject a sheath zeroes the field and the
deformed mound nucleus will not re-ignite from rest, and cells cannot be added after
``World.finalize``. So the sheath is formed WITHOUT a rebuild, in the one continuous
world, by FREEZING the mound's own lateral-boundary cells into immobile, cohesive ECM
at culmination onset (``_install_sheath``): every body cell whose lateral radius exceeds
``SHEATH_INNER_FRAC`` of the mound radius is re-typed to ECM (strong self-adhesion,
chemotaxis off, pinned down) -- a rigid low-mobility lateral wall. The AUTO oscillator
nucleus is never converted (it must keep firing), and the top is left open (conversion
is by lateral radius, so apical cells on the axis stay cells) = the apical opening.

This is a PROXY for a secreted acellular sheath (it is built from boundary cells, not
secreted matrix), and it changes the inner cell count, so the clean A/B is WAVES vs
NO-OSCILLATION AT FIXED SHEATH (same geometry, only the oscillation toggles) -- exactly
the load-bearing test. sheath on vs off is the secondary comparison.

ARMS: sheath {on, off} x oscillation {waves, no_wave} x gravity {0, 0.1, 0.2} x 2 seeds.
HONESTY: throwaway, to LEARN. Nothing forces the stalk down; the medium is held at its
committed working parameters and only sheath / oscillation / gravity are varied.

  python -m viva_cpm_studies.dicty.culmination_sheath_spike --g 0.1 --seed 1 --arm waves --sheath on
"""
from __future__ import annotations

import argparse

import numpy as np

from . import savill_metrics as M
from .culmination_self_organized import CULM_LATTICE, SWEEP_CULM, SWEEP_MOUND
from .savill_aggregation import (AUTO, PRESPORE, PRESTALK, build_aggregation_scene,
                                 quiesce_off_wavefront)
from .savill_culmination import (DEPOSIT_EVERY, ECM, ECM_ANCHOR, ECM_Z,
                                 N_PATHFINDER, PATHFINDER, SPORE, SPORE_REFR,
                                 STALK, _set_contacts)
from .savill_run import SAMPLE_EVERY
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

# a body cell whose lateral radius exceeds this fraction of the mound's (straggler-
# robust, 88th-percentile) lateral radius is frozen into the ECM sheath wall. The
# reduced-scale mound is a flat disk (r~10, h~7) with a few stragglers at r~20-25 that
# would inflate a plain max; the percentile keeps the threshold on the real mound so a
# substantial ring wall (~25 cells) forms around a testable inner core (~25 spore).
SHEATH_INNER_FRAC = 0.6
SHEATH_RADIUS_PCTILE = 88


def _install_sheath(world, *, lineage_stalk, spore_ids, auto_ids, gravity):
    """Freeze the mound's outer lateral-shell cells into immobile cohesive ECM (a rigid
    lateral sheath wall; top open). The AUTO oscillator nucleus is never frozen. Returns
    (sheath_ids, inner_stalk, inner_spore) -- the lineages that remain mobile inside."""
    coms = np.asarray(world.cell_coms())
    body = list(lineage_stalk) + list(spore_ids) + list(auto_ids)
    cx, cy = coms[body, 0].mean(), coms[body, 1].mean()
    r = np.hypot(coms[:, 0] - cx, coms[:, 1] - cy)
    r_ref = float(np.percentile(r[body], SHEATH_RADIUS_PCTILE))
    thresh = SHEATH_INNER_FRAC * r_ref
    sheath, inner_stalk, inner_spore = [], [], []
    for c in lineage_stalk:
        if r[c] > thresh:
            world.set_cell_type(c, ECM); sheath.append(c)
        else:
            inner_stalk.append(c)
    for c in spore_ids:
        if r[c] > thresh:
            world.set_cell_type(c, ECM); sheath.append(c)
        else:
            inner_spore.append(c)
    # pin the sheath down hard (immobile wall); chemotaxis off is handled by _set_contacts
    world.set_external_potential(ECM, 0.0, 0.0, -max(float(gravity), ECM_ANCHOR))
    return sheath, inner_stalk, inner_spore


def run_sheathed_culmination(*, seed=1, oscillate=True, gravity_strength=0.0,
                             sheath=True, mound_mcs=SWEEP_MOUND, culm_mcs=SWEEP_CULM,
                             signal_gated=False):
    """One CONTINUOUS self-organized world: aggregate -> differentiate -> (optional)
    freeze the lateral shell into an ECM sheath -> culminate. The field is never reset,
    so the oscillator keeps firing. Returns flow + geometry + trajectories.

    ``signal_gated=True`` (opt-in) gates the climbing-prespore motility on the cAMP
    wavefront during culmination (off-wavefront spore -> stiff QUIESCENT); default OFF."""
    w, ef, chem, ids = build_aggregation_scene(seed=seed, lattice=CULM_LATTICE,
                                               self_organized=True, gated=True,
                                               follow_after=None, signal_gated=signal_gated)
    f = ef.field_idx
    for _ in range(mound_mcs):
        chem.step()
    # differentiate (same energetics as culmination_self_organized)
    coms = np.asarray(w.cell_coms())
    prestalk, prespore = list(ids[PRESTALK]), list(ids[PRESPORE])
    order = sorted(prestalk, key=lambda c: coms[c, 2])
    path_ids, stalk_ids = order[:N_PATHFINDER], order[N_PATHFINDER:]
    for c in stalk_ids:
        w.set_cell_type(c, STALK)
    for c in path_ids:
        w.set_cell_type(c, PATHFINDER)
    for c in prespore:
        w.set_cell_type(c, SPORE)
    for t in (STALK, PATHFINDER, ECM, AUTO):
        w.set_chemotaxis(f, t, 0.0)
    _set_contacts(w)
    g = float(gravity_strength)
    for t in (AUTO, STALK, PATHFINDER, SPORE, SPORE_REFR):
        w.set_external_potential(t, 0.0, 0.0, -g)
    w.set_external_potential(ECM, 0.0, 0.0, -max(g, ECM_ANCHOR))
    ef.type_a[AUTO] = ef.params.a_osc if oscillate else ef.params.a_relay
    lineage_stalk = list(stalk_ids) + list(path_ids)
    auto_ids = list(ids[AUTO])
    n_sheath = 0
    if sheath:
        sh, lineage_stalk, prespore = _install_sheath(
            w, lineage_stalk=lineage_stalk, spore_ids=prespore, auto_ids=auto_ids,
            gravity=g)
        n_sheath = len(sh)
    spore_wc = WavefrontChemotaxis(w, ef, ef.params, responsive_type=SPORE,
                                   refractory_type=SPORE_REFR,
                                   lambda_chemo=DEFAULT_LAMBDA_CHEMO,
                                   cell_ids=prespore, gated=True)
    # QUIESCENT contacts were registered pre-finalize by build_aggregation_scene
    # (signal_gated=True); the engine locks contacts at finalize, so nothing to set here.
    deposited = []
    coms_hist, steps = [], []
    for k in range(culm_mcs + 1):
        if k % SAMPLE_EVERY == 0:
            coms_hist.append(np.asarray(w.cell_coms(), dtype=float))
            steps.append(k)
        if k < culm_mcs:
            ef.step(advance=False)          # 20b10cb firing fix; field never reset
            spore_wc.gate()
            if signal_gated:
                quiesce_off_wavefront(w, [spore_wc])
            if k % DEPOSIT_EVERY == 0:
                cm = np.asarray(w.cell_coms())
                tps = w.cell_types()
                for c in lineage_stalk:
                    if c not in deposited and tps[c] == STALK and cm[c, 2] < ECM_Z:
                        w.set_cell_type(c, ECM)
                        deposited.append(c)
            w.step(1)
    coms_hist = np.stack(coms_hist)
    steps = np.array(steps)
    flow = M.culmination_flow(coms_hist, steps, lineage_stalk, prespore)
    geom = M.stalk_geometry(coms_hist, lineage_stalk, prespore)
    spore_z = coms_hist[:, prespore, 2].mean(axis=1)
    stalk_z = coms_hist[:, lineage_stalk, 2].mean(axis=1)
    field_amp = float(np.asarray(w.field_conc(f)).max())
    return {"spore_z": spore_z, "stalk_z": stalk_z, "flow": flow, "geom": geom,
            "n_sheath": n_sheath, "field_amp": field_amp, "n_inner_spore": len(prespore),
            "seed": seed, "oscillate": oscillate, "gravity": g, "sheath": sheath}


_COLS = ["g", "sheath", "arm", "seed", "spore_dz", "stalk_dz", "spore_vz", "stalk_vz",
         "reverse_fountain", "stalk_len", "n_sheath", "n_inner_spore", "field_amp"]


def run_cell(g, seed, arm, sheath, *, mound=SWEEP_MOUND, culm=SWEEP_CULM):
    r = run_sheathed_culmination(seed=seed, oscillate=(arm == "waves"),
                                 gravity_strength=g, sheath=sheath,
                                 mound_mcs=mound, culm_mcs=culm)
    sz, tz, fl, geom = r["spore_z"], r["stalk_z"], r["flow"], r["geom"]
    return {"g": g, "sheath": "on" if sheath else "off", "arm": arm, "seed": seed,
            "spore_dz": round(float(sz[-1] - sz[0]), 2),
            "stalk_dz": round(float(tz[-1] - tz[0]), 2),
            "spore_vz": round(fl["spore_vz"], 3), "stalk_vz": round(fl["stalk_vz"], 3),
            "reverse_fountain": fl["reverse_fountain"],
            "stalk_len": round(geom["stalk_length"], 1),
            "n_sheath": r["n_sheath"], "n_inner_spore": r["n_inner_spore"],
            "field_amp": round(r["field_amp"], 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=["waves", "no_wave"], required=True)
    ap.add_argument("--sheath", choices=["on", "off"], required=True)
    ap.add_argument("--mound", type=int, default=SWEEP_MOUND)
    ap.add_argument("--culm", type=int, default=SWEEP_CULM)
    ap.add_argument("--header", action="store_true")
    a = ap.parse_args(argv)
    if a.header:
        print(",".join(_COLS), flush=True)
    row = run_cell(a.g, a.seed, a.arm, a.sheath == "on", mound=a.mound, culm=a.culm)
    print(",".join(str(row[c]) for c in _COLS), flush=True)
    return row


if __name__ == "__main__":
    main()
