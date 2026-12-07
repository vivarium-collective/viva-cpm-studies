"""Study #3 CRUX, re-run on the SELF-ORGANIZED medium (commit 20b10cb firing fix).

On the single external PACEMAKER (8ffbc58) the periodic cAMP waves were NOT load-
bearing for culmination: no gravity window existed where the waves arm drove a
reverse fountain (stalk DOWN / spore UP) while a no-oscillation control failed --
both arms rose together at g=0 (surface-tension ballooning) and both collapsed at
g>=0.05. This module re-runs the SAME crux on the self-organized medium, now that
the 20b10cb fix makes that medium actually FIRE in the moving-cell loop.

SELF-ORGANIZED medium, held at the committed working parameters (nucleus, eps, the
firing fix); ONLY gravity + the oscillation on/off control are varied:
  - the base AUTO nucleus from ``build_aggregation_scene(self_organized=True)`` is the
    oscillator (NUCLEUS_SIZE / EPS_SCALE defaults); it sustained a periodic, radiating,
    mound-driving train once the field was diffused ONCE per MCS (20b10cb).
  - culmination steps the field with ``ef.step(advance=False)`` so ``world.step`` owns
    the single per-MCS diffusion (the 20b10cb fix; otherwise the field diffuses twice
    and quenches).
  - OSCILLATION ON (waves arm): ``ef.type_a[AUTO] = a_osc`` -- the nucleus self-excites
    and fires a real train. NO-OSCILLATION control: ``ef.type_a[AUTO] = a_relay`` -- the
    nucleus is merely conductive, never self-excites, so the field relaxes to rest (the
    paper's load-bearing control, the self-organized analogue of clearing the pacemaker).

COM-RELATIVE: the self-organized mound nucleates OFF-CENTRE (symmetry breaking), so the
readouts must not assume a fixed lattice centre. The culmination observables used here
(``culmination_flow`` signed stalk/spore vz + ``reverse_fountain``; ``stalk_geometry``
length/anchor/width) are VERTICAL-AXIS (z) and LINEAGE-RELATIVE by construction --
gravity and the stalk/spore axis stay along z, and nothing is measured against a fixed
xy centre -- so they are COM-relative without extra lateral re-centring.

FEASIBILITY ONLY (honesty gate): nothing forces the stalk down. Hold the medium fixed
and vary only gravity + the oscillation toggle; report whichever way it comes out.

  python -m viva_cpm_studies.dicty.culmination_self_organized --g 0.1 --seed 1 --arm waves
"""
from __future__ import annotations

import argparse

import numpy as np

from . import savill_metrics as M
from .savill_aggregation import (AUTO, PRESPORE, PRESTALK, build_aggregation_scene,
                                 quiesce_off_wavefront)
from .savill_culmination import (DEPOSIT_EVERY, ECM, ECM_ANCHOR, ECM_Z,
                                 N_PATHFINDER, PATHFINDER, SPORE, SPORE_REFR,
                                 STALK, _set_contacts)
from .savill_run import SAMPLE_EVERY
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

# a TALLER box (as in the pacemaker crux, culmination_run) gives the stalk/spore axis
# vertical headroom; nx, ny unchanged from the aggregation foundation.
CULM_LATTICE = (48, 48, 44)
SWEEP_MOUND = 6000        # self-organized aggregation -> standing mound
SWEEP_CULM = 5000         # culmination phase (collapse is <500 MCS; rise by ~3000)


def differentiate_so(world, ef, ids, *, oscillate, gravity_strength):
    """Re-type the self-organized mound into stalk / pathfinder / spore and wire the
    culmination energetics, KEEPING the base AUTO nucleus as the self-organized
    oscillator. ``oscillate`` sets the AUTO excitability (a_osc = fires / a_relay =
    no-oscillation control). Returns (spore_wc, stalk_lineage_ids, spore_ids, auto_ids)."""
    f = ef.field_idx
    coms = np.asarray(world.cell_coms())
    prestalk = list(ids[PRESTALK])
    prespore = list(ids[PRESPORE])
    order = sorted(prestalk, key=lambda c: coms[c, 2])      # lowest z first
    path_ids = order[:N_PATHFINDER]
    stalk_ids = order[N_PATHFINDER:]
    for c in stalk_ids:
        world.set_cell_type(c, STALK)
    for c in path_ids:
        world.set_cell_type(c, PATHFINDER)
    for c in prespore:
        world.set_cell_type(c, SPORE)
    # chemotaxis: only spore climbs; stalk lineage + ECM + the AUTO oscillator are inactive
    for t in (STALK, PATHFINDER, ECM, AUTO):
        world.set_chemotaxis(f, t, 0.0)
    _set_contacts(world)
    g = float(gravity_strength)
    for t in (AUTO, STALK, PATHFINDER, SPORE, SPORE_REFR):
        world.set_external_potential(t, 0.0, 0.0, -g)
    world.set_external_potential(ECM, 0.0, 0.0, -max(g, ECM_ANCHOR))
    # oscillation on/off control: the base AUTO nucleus self-excites (a_osc) or is a
    # passive conductor (a_relay). Everything else (differentiated cells + medium) is
    # relay/conductive via the field's a_medium, unchanged.
    ef.type_a[AUTO] = ef.params.a_osc if oscillate else ef.params.a_relay
    spore_wc = WavefrontChemotaxis(world, ef, ef.params, responsive_type=SPORE,
                                   refractory_type=SPORE_REFR,
                                   lambda_chemo=DEFAULT_LAMBDA_CHEMO,
                                   cell_ids=prespore, gated=True)
    return spore_wc, list(stalk_ids) + list(path_ids), list(prespore), list(ids[AUTO])


def run_culmination_so(*, seed=1, oscillate=True, gravity_strength=0.0,
                       mound_mcs=SWEEP_MOUND, culm_mcs=SWEEP_CULM, movie_frames=None,
                       signal_gated=False):
    """Build a self-organized mound then culminate on it. Returns the flow + geometry
    metrics and the spore/stalk mean-z trajectories over the culmination phase.

    ``signal_gated=True`` (opt-in) gates the climbing-prespore MOTILITY on the cAMP
    wavefront during culmination too (off-wavefront spore -> stiff QUIESCENT), the same
    mechanism the aggregation listener applies; default OFF = unchanged."""
    w, ef, chem, ids = build_aggregation_scene(seed=seed, lattice=CULM_LATTICE,
                                               self_organized=True, gated=True,
                                               follow_after=None, signal_gated=signal_gated)
    cx, cy = chem.centre
    for _ in range(mound_mcs):
        chem.step()
    spore_wc, stalk_ids, spore_ids, auto_ids = differentiate_so(
        w, ef, ids, oscillate=oscillate, gravity_strength=gravity_strength)
    # QUIESCENT contacts were registered pre-finalize by build_aggregation_scene
    # (signal_gated=True); the engine locks contacts at finalize, so nothing to set here.
    ecm_ids = []
    coms, steps = [], []
    for k in range(culm_mcs + 1):
        if k % SAMPLE_EVERY == 0:
            coms.append(np.asarray(w.cell_coms(), dtype=float))
            steps.append(k)
        if movie_frames is not None and k % (SAMPLE_EVERY * 5) == 0:
            movie_frames.append(_vertical_frame(w, ef, k, coms[-1], spore_ids))
        if k < culm_mcs:
            # 20b10cb firing fix: advance=False so world.step owns the single diffusion.
            ef.step(advance=False)
            spore_wc.gate()
            if signal_gated:
                quiesce_off_wavefront(w, [spore_wc])
            if k % DEPOSIT_EVERY == 0:
                cm = np.asarray(w.cell_coms())
                tps = w.cell_types()
                for c in stalk_ids:
                    if c not in ecm_ids and tps[c] == STALK and cm[c, 2] < ECM_Z:
                        w.set_cell_type(c, ECM)
                        ecm_ids.append(c)
            w.step(1)
    coms = np.stack(coms)
    steps = np.array(steps)
    flow = M.culmination_flow(coms, steps, stalk_ids, spore_ids)
    geom = M.stalk_geometry(coms, stalk_ids, spore_ids)
    spore_z = coms[:, spore_ids, 2].mean(axis=1)
    stalk_z = coms[:, stalk_ids, 2].mean(axis=1)
    return {"coms": coms, "steps": steps, "stalk_ids": np.array(stalk_ids),
            "spore_ids": np.array(spore_ids), "ecm_ids": np.array(ecm_ids),
            "auto_ids": np.array(auto_ids), "spore_z": spore_z, "stalk_z": stalk_z,
            "seed": seed, "oscillate": oscillate, "gravity": gravity_strength,
            "flow": flow, "geom": geom, "centre": np.array([cx, cy]),
            "dims": np.array(w.dims())}


def _vertical_frame(world, ef, k, com_frame, spore_ids):
    """x-z vertical slice through the aggregate's OWN y-COM (COM-relative, since the
    self-organized mound is off-centre): rows = z (height), cols = x -> shows the axis."""
    nx, ny, nz = world.dims()
    cy = int(round(np.clip(com_frame[spore_ids, 1].mean(), 0, ny - 1)))
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)[:, cy, :]
    fld = np.asarray(world.field_conc(ef.field_idx)).reshape(nz, ny, nx)[:, cy, :]
    return {"dims": [nx, nz, 1], "labels": [int(v) for v in owner.ravel()],
            "cell_types": list(world.cell_types()), "step": k,
            "field": [float(v) for v in fld.ravel()]}


_COLS = ["g", "arm", "seed", "spore_z0", "spore_zf", "spore_dz", "spore_zmax",
         "stalk_dz", "stalk_vz", "spore_vz", "reverse_fountain", "stalk_len", "anchored"]


def run_cell(g, seed, arm, *, mound=SWEEP_MOUND, culm=SWEEP_CULM):
    r = run_culmination_so(seed=seed, oscillate=(arm == "waves"), gravity_strength=g,
                           mound_mcs=mound, culm_mcs=culm)
    sz, tz, f, geom = r["spore_z"], r["stalk_z"], r["flow"], r["geom"]
    return {"g": g, "arm": arm, "seed": seed,
            "spore_z0": round(float(sz[0]), 2), "spore_zf": round(float(sz[-1]), 2),
            "spore_dz": round(float(sz[-1] - sz[0]), 2), "spore_zmax": round(float(sz.max()), 2),
            "stalk_dz": round(float(tz[-1] - tz[0]), 2),
            "stalk_vz": round(f["stalk_vz"], 3), "spore_vz": round(f["spore_vz"], 3),
            "reverse_fountain": f["reverse_fountain"],
            "stalk_len": round(geom["stalk_length"], 1), "anchored": geom["anchored"]}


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
    print(",".join(str(row[c]) for c in _COLS), flush=True)
    return row


if __name__ == "__main__":
    main()
