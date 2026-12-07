"""M2 -- ACELLULAR confining sheath that does NOT consume the climbing cells.

Fixes the 8891fb0 spike confound. That throwaway built the sheath by FREEZING the
mound's own outer prespore/prestalk cells into ECM, which REMOVED them from the
climbing pool (``n_inner_spore`` dropped ~48 -> ~25): confinement and cell-depletion
were entangled, so a changed fountain could not be attributed to confinement alone.

ROUTE A (dedicated reserved cells), chosen over route B (``set_external_potential``).
``set_external_potential(cell_type, fx, fy, fz)`` is a UNIFORM per-type force vector --
the same direction for every cell of a type, independent of position. A single uniform
vector cannot point radially inward on all sides of a column, so it cannot form a
confining wall (it would shove the whole aggregate one way). Route B is therefore not a
true sheath. Route A builds a real physical wall from DEDICATED extra cells:

  - At BUILD time (pre-finalize, via ``build_aggregation_scene(pre_finalize_hook=...)``,
    because the engine forbids ``add_cell`` after ``finalize`` and LOCKS contacts there)
    we mint a thin ring of ``SHEATH_RESERVE`` pillars around the culmination column and
    declare their contacts AND the differentiated types' contacts (6-10) up front.
  - During the mound phase the pillars are INERT: no chemotaxis, slippery (non-adhesive)
    contacts, so they neither climb nor fuse with nor absorb any aggregate cell.
  - At culmination ONSET they are ACTIVATED by a type-switch SHEATH_RESERVE -> ECM, whose
    stiff cohesive contacts (pre-declared) make them a rigid tube wall that confines the
    column. The ring is open at the top (pillars stop at ``SHEATH_Z1``) = apical opening.

Because the wall is dedicated extra cells, NO climbing prespore/prestalk is ever
converted: the inner climbing pool is preserved (vs the no-sheath run), unlike 8891fb0.

FINALIZE-LOCK FIX folded in. The pre-finalize hook calls ``_set_contacts`` (the full
post-differentiation adhesion matrix over types 6-10) BEFORE ``finalize``, repairing the
latent no-op where the existing culmination set those contacts post-finalize (the engine
ignored them). Differentiated-type adhesion -- and the ECM sheath's confining stiffness --
are therefore actually active here; the confinement the test measures is the proof.

  python -m viva_cpm_studies.dicty.culmination_acellular_sheath --g 0.0 --seed 1 \
      --arm waves --sheath on
"""
from __future__ import annotations

import argparse

import numpy as np

from . import savill_metrics as M
from .culmination_self_organized import (CULM_LATTICE, SWEEP_CULM, SWEEP_MOUND,
                                         differentiate_so)
from .savill_aggregation import (AUTO, LAMBDA_V, LAMBDA_S, PRESPORE, PRESTALK,
                                 S_TARGET, build_aggregation_scene,
                                 quiesce_off_wavefront)
from .savill_culmination import (DEPOSIT_EVERY, ECM, ECM_Z, SPORE, STALK,
                                 _set_contacts)
from .savill_run import SAMPLE_EVERY

# Dedicated acellular-sheath reserve type (inert pillar before activation; becomes ECM
# at culmination onset). Continues the type table past QUIESCENT (11).
SHEATH_RESERVE = 12

# Ring geometry (reduced-scale box 48x48x44). The spore mound at culmination onset spans
# a lateral radius of ~14-16 from the column axis (measured: mean ~14, p75 ~16), so the
# wall is placed JUST OUTSIDE it (not inside, which merely shoves the core outward -- the
# 12-pillar/r=11 Task-5 failure), and made DENSE (contiguous posts, not a sparse cage) so
# cells cannot slip between pillars, and TALL (spans the column; top left open = apical
# opening). Pillar anchors are generated at a fine angular pitch and de-duplicated to a
# contiguous tube of 2x2 posts.
R_SHEATH = 16.0           # ring radius (lattice voxels); just outside the ~14-16 mound
N_PILLAR_ANCHORS = 96     # candidate anchors around the circle (de-duped to a dense tube)
PILLAR_W = 2              # pillar xy footprint (voxels)
SHEATH_Z0 = 1             # base of the wall (near the substratum)
SHEATH_Z1 = 34            # top of the wall; the ~10 voxels above (box nz=44) stay open
# inert-pillar adhesion: cohesive enough to hold the pillar (self), but SLIPPERY to every
# aggregate type (high J = weak adhesion) so it neither fuses with nor absorbs a cell.
J_RESERVE_SELF, J_RESERVE_MED, J_RESERVE_CELL = 2.0, 6.0, 10.0


def _declare_sheath_and_culmination_contacts(world, ef):
    """Pre-finalize: the full differentiated-type adhesion matrix (types 6-10; the
    finalize-lock fix) PLUS the inert SHEATH_RESERVE row. Called inside the build hook."""
    _set_contacts(world)                         # types 6-10 adhesion, now REAL (pre-finalize)
    world.set_chemotaxis(ef.field_idx, SHEATH_RESERVE, 0.0)
    world.set_connectivity(SHEATH_RESERVE, True)
    world.set_contact(SHEATH_RESERVE, SHEATH_RESERVE, J_RESERVE_SELF)
    world.set_contact(0, SHEATH_RESERVE, J_RESERVE_MED)
    for t in range(1, SHEATH_RESERVE):           # slippery to every aggregate/diff type
        world.set_contact(t, SHEATH_RESERVE, J_RESERVE_CELL)


def _reserve_ring(world, centre, *, r=R_SHEATH, anchors=N_PILLAR_ANCHORS, w=PILLAR_W,
                  z0=SHEATH_Z0, z1=SHEATH_Z1):
    """Mint a DENSE, tall ring of inert SHEATH_RESERVE pillars around ``centre``
    (pre-finalize). Candidate anchors are placed at a fine angular pitch and de-duplicated
    to distinct integer grid positions, so the 2x2 posts tile into a near-continuous tube
    with no gaps for cells to slip through. Returns their cell ids."""
    cx, cy = centre
    nx, ny, nz = world.dims()
    z1 = min(z1, nz)
    vol = float(w * w * (z1 - z0))
    seen, ids = set(), []
    for k in range(anchors):
        th = 2.0 * np.pi * k / anchors
        x = int(round(cx + r * np.cos(th)))
        y = int(round(cy + r * np.sin(th)))
        x = max(0, min(nx - w, x)); y = max(0, min(ny - w, y))
        if (x, y) in seen:                 # a post already tiles this grid anchor
            continue
        seen.add((x, y))
        cid = world.add_cell(SHEATH_RESERVE, vol, LAMBDA_V, S_TARGET, LAMBDA_S)
        world.seed_block(cid, x, y, z0, x + w, y + w, z1)
        ids.append(cid)
    return ids


def run_acellular_sheath_culmination(*, seed=1, oscillate=True, gravity_strength=0.0,
                                     sheath=True, mound_mcs=SWEEP_MOUND,
                                     culm_mcs=SWEEP_CULM, signal_gated=False):
    """One CONTINUOUS self-organized world (field never reset): reserve the sheath ring
    pre-finalize (if ``sheath``) -> aggregate -> differentiate -> ACTIVATE the ring into a
    stiff ECM tube at culmination onset -> culminate. The climbing prespore pool is never
    converted, so it is preserved whether or not the sheath is present.

    ``signal_gated=True`` gates climbing-spore motility on the cAMP wavefront during
    culmination (off-wavefront spore -> stiff QUIESCENT), the aggregation listener's
    mechanism. Returns flow + geometry + confinement/preservation/field observables."""
    reserve_ids: list[int] = []

    def hook(world, ef, centre):
        _declare_sheath_and_culmination_contacts(world, ef)
        if sheath:
            reserve_ids.extend(_reserve_ring(world, centre))

    w, ef, chem, ids = build_aggregation_scene(
        seed=seed, lattice=CULM_LATTICE, self_organized=True, gated=True,
        follow_after=None, signal_gated=signal_gated, pre_finalize_hook=hook)
    f = ef.field_idx
    axis = chem.centre            # ring / column axis (xy); the wall sits at R_SHEATH
    for _ in range(mound_mcs):
        chem.step()
    # differentiate the mound (keeps the AUTO oscillator firing); adhesion is REAL now
    # because _set_contacts ran pre-finalize via the hook.
    spore_wc, stalk_ids, spore_ids, auto_ids = differentiate_so(
        w, ef, ids, oscillate=oscillate, gravity_strength=gravity_strength)
    # ACTIVATE the acellular sheath: inert reserve pillars -> stiff cohesive ECM tube.
    for c in reserve_ids:
        w.set_cell_type(c, ECM)

    def spore_radius():
        cm = np.asarray(w.cell_coms())[spore_ids]
        cx, cy = cm[:, 0].mean(), cm[:, 1].mean()
        return float(np.hypot(cm[:, 0] - cx, cm[:, 1] - cy).mean())

    def confinement():
        """Axis-relative confinement vs the wall: mean lateral distance of the spore
        cells from the ring axis, and how many sit OUTSIDE the wall radius R_SHEATH
        (escaped). A confining wall lowers both relative to the no-sheath run."""
        cm = np.asarray(w.cell_coms())[spore_ids]
        d = np.hypot(cm[:, 0] - axis[0], cm[:, 1] - axis[1])
        return float(d.mean()), int((d > R_SHEATH).sum())

    deposited = []
    coms_hist, steps = [], []
    # the self-organized oscillator fires PERIODICALLY (period ~2000 MCS), so the
    # instantaneous field max at any one step is phase-dependent (near 0 in a trough).
    # Track the PEAK over the phase: it stays high iff the oscillator still sustains.
    field_amp_peak = 0.0
    for k in range(culm_mcs + 1):
        if k % SAMPLE_EVERY == 0:
            coms_hist.append(np.asarray(w.cell_coms(), dtype=float))
            steps.append(k)
        field_amp_peak = max(field_amp_peak, float(np.asarray(w.field_conc(f)).max()))
        if k < culm_mcs:
            ef.step(advance=False)              # 20b10cb firing fix; field never reset
            spore_wc.gate()
            if signal_gated:
                quiesce_off_wavefront(w, [spore_wc])
            if k % DEPOSIT_EVERY == 0:
                cm = np.asarray(w.cell_coms())
                tps = w.cell_types()
                for c in stalk_ids:
                    if c not in deposited and tps[c] == STALK and cm[c, 2] < ECM_Z:
                        w.set_cell_type(c, ECM)
                        deposited.append(c)
            w.step(1)
    coms_hist = np.stack(coms_hist)
    steps = np.array(steps)
    flow = M.culmination_flow(coms_hist, steps, stalk_ids, spore_ids)
    geom = M.stalk_geometry(coms_hist, stalk_ids, spore_ids)
    spore_z = coms_hist[:, spore_ids, 2].mean(axis=1)
    stalk_z = coms_hist[:, stalk_ids, 2].mean(axis=1)
    # confirm the activated wall survived as a stiff ECM tube (pre-declared ECM contacts
    # actually took effect): how many reserved pillars are still ECM at the end.
    end_types = w.cell_types()
    n_wall_ecm = sum(1 for c in reserve_ids if end_types[c] == ECM)
    axis_radius, n_escaped = confinement()
    return {"spore_z": spore_z, "stalk_z": stalk_z, "flow": flow, "geom": geom,
            "n_sheath": len(reserve_ids), "n_wall_ecm": n_wall_ecm,
            "n_inner_spore": len(spore_ids), "spore_radius": spore_radius(),
            "axis_radius": axis_radius, "n_escaped": n_escaped,
            "field_amp": field_amp_peak, "seed": seed, "oscillate": oscillate,
            "gravity": float(gravity_strength), "sheath": sheath}


_COLS = ["g", "sheath", "arm", "seed", "spore_dz", "stalk_dz", "spore_vz", "stalk_vz",
         "reverse_fountain", "stalk_len", "n_sheath", "n_inner_spore", "spore_radius",
         "field_amp"]


def run_cell(g, seed, arm, sheath, *, mound=SWEEP_MOUND, culm=SWEEP_CULM,
             signal_gated=False):
    r = run_acellular_sheath_culmination(
        seed=seed, oscillate=(arm == "waves"), gravity_strength=g, sheath=sheath,
        mound_mcs=mound, culm_mcs=culm, signal_gated=signal_gated)
    sz, tz, fl, geom = r["spore_z"], r["stalk_z"], r["flow"], r["geom"]
    return {"g": g, "sheath": "on" if sheath else "off", "arm": arm, "seed": seed,
            "spore_dz": round(float(sz[-1] - sz[0]), 2),
            "stalk_dz": round(float(tz[-1] - tz[0]), 2),
            "spore_vz": round(fl["spore_vz"], 3), "stalk_vz": round(fl["stalk_vz"], 3),
            "reverse_fountain": fl["reverse_fountain"],
            "stalk_len": round(geom["stalk_length"], 1),
            "n_sheath": r["n_sheath"], "n_inner_spore": r["n_inner_spore"],
            "spore_radius": round(r["spore_radius"], 2),
            "field_amp": round(r["field_amp"], 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=["waves", "no_wave"], required=True)
    ap.add_argument("--sheath", choices=["on", "off"], required=True)
    ap.add_argument("--signal-gated", action="store_true")
    ap.add_argument("--mound", type=int, default=SWEEP_MOUND)
    ap.add_argument("--culm", type=int, default=SWEEP_CULM)
    ap.add_argument("--header", action="store_true")
    a = ap.parse_args(argv)
    if a.header:
        print(",".join(_COLS), flush=True)
    row = run_cell(a.g, a.seed, a.arm, a.sheath == "on", mound=a.mound, culm=a.culm,
                   signal_gated=a.signal_gated)
    print(",".join(str(row[c]) for c in _COLS), flush=True)
    return row


if __name__ == "__main__":
    main()
