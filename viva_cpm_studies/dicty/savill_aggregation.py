"""Reduced-scale 3D Dictyostelium aggregation scene (Savill & Hogeweg 1997 SPIKE).

3D analogue of ``scenes.build_streaming_scene``: a monolayer of chemotactic
prestalk/prespore amoebae on the ground (z=0 wall of a "noflux" lattice) with a
small autocycling cluster at the lattice-centre column that drives excitable
cAMP waves through the REUSED foundation (``ExcitableField`` pacemaker +
``WavefrontChemotaxis`` c>c_th and v<r_th gate). Native viva-cpm; no engine change.

REDUCTION (documented modeling decision; paper values in brackets)
  lattice 48x48x28 [150x150x100] (CONTRACT scale; the SPIKE used z=12 and the
  mound hit the ceiling); 64 cells = 4 autocycling + 12 prestalk + 48 prespore
  [832; 4 / 20% / 80%] so prestalk:prespore = 12:48 = 1:4 as in the paper;
  target volume 48 voxels (4x4x3 block) [68]; ground coverage 64*16/2304 =
  seed-footprint ground coverage 64*16/2304 = 44% [59%] (inside the 40-55% band; cells
  relax to ~39 voxels). The faithful-SHAPE part: a sparse
  non-confluent monolayer (so cells must migrate to meet), 1:4 prestalk:prespore
  ratio, centre pacemaker cluster, wave period >> wave transit time across the
  box. Box is ~1/3 linear scale, so streams are short and mounds small.

TYPE CODES (CPM types; chemotaxis toggles resp<->refr each MCS, so each kind
needs a responsive and a refractory twin that share contact energies)
  0 medium
  1 autocycling (a): no chemotaxis, pacemaker site, adhesion as prestalk
  2 prestalk responsive (k)     4 prestalk refractory (k, gate off)
  3 prespore responsive (p)     5 prespore refractory (p, gate off)

MODELING DECISIONS (provenance: theory / us, NOT paper-stated numbers; the
Fig 1 caption J list is ambiguous in the PDF, Open decision #1)
  Principle (paper Sec 2): homotypic adhesion stronger than heterotypic, cell-
  medium J high so cells cohere; sorting by differential adhesion.
  J(cell,medium)=8; J(k,k)=J(a,a)=J(a,k)=2; J(p,p)=3; J(k,p)=J(a,p)=6.
  (lower J = stronger adhesion.) Twins share their kind's row.
  lambda_V=5.0; surface constraint OFF (lambda_S=0: the engine's surface
  measure is not voxel-face area, 452 for a 4x4x3 block, so an S target would be
  arbitrary). Paper states none of these.
  Temperature 4.0 (viva-cpm scale, as in scenes.py). lambda_chemo = foundation
  DEFAULT (500). Pacemaker period 600 MCS (foundation scene uses 1200 in 2D;
  shorter here because the box is small). Gravity: ``set_gravity`` applies a
  per-type external force (-y, -z) toggled on after a chosen step (paper: after
  25 waves); not exercised by the spike.
"""
from __future__ import annotations

import numpy as np

from viva_cpm.cpm_core import World

from .camp_kinetics import CampParams
from .excitable_field import ExcitableField
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

LATTICE = (48, 48, 28)
TEMP = 4.0
PERIOD = 600
MEDIUM, AUTO, PRESTALK, PRESPORE, PRESTALK_REFR, PRESPORE_REFR = 0, 1, 2, 3, 4, 5
TYPE_NAMES = {MEDIUM: "medium", AUTO: "autocycling", PRESTALK: "prestalk",
              PRESPORE: "prespore", PRESTALK_REFR: "prestalk (gate off)",
              PRESPORE_REFR: "prespore (gate off)"}
J_CELL_MEDIUM, J_PRESTALK, J_PRESPORE, J_HETERO = 8.0, 2.0, 3.0, 6.0
V_TARGET, LAMBDA_V, S_TARGET, LAMBDA_S = 48.0, 5.0, 0.0, 0.0
PITCH, ORIGIN, BLOCK = 5, 2, (4, 4, 3)

_KIND = {AUTO: "k", PRESTALK: "k", PRESTALK_REFR: "k",
         PRESPORE: "p", PRESPORE_REFR: "p"}


def _J(a, b):
    if a == MEDIUM or b == MEDIUM:
        return J_CELL_MEDIUM
    ka, kb = _KIND[a], _KIND[b]
    if ka != kb:
        return J_HETERO
    return J_PRESTALK if ka == "k" else J_PRESPORE


def set_gravity(world, on: bool, strength: float = 1.0) -> None:
    """Slug-onset bias: external force (-y, -z) on every cell type; off = 0."""
    f = -float(strength) if on else 0.0
    for t in (AUTO, PRESTALK, PRESPORE, PRESTALK_REFR, PRESPORE_REFR):
        world.set_external_potential(t, 0.0, f, f)


def _placements(lattice, seed, n_prestalk, n_prespore, n_autocycling):
    """Deterministic cell layout: list of ((slot_i, slot_j), type) + centre slot.

    Shared by build_aggregation_scene (the runner) and the composite factory so
    the composite substrate and the runner seed the identical cells.
    """
    nx, ny, _ = lattice
    ns = (nx - ORIGIN - BLOCK[0]) // PITCH + 1
    ms = (ny - ORIGIN - BLOCK[1]) // PITCH + 1
    ci, cj = ns // 2, ms // 2
    # autocycling cluster: centre slot then its 4-neighbours (plus shape)
    near = [(ci, cj), (ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)]
    auto_slots = near[:n_autocycling]
    rng = np.random.default_rng(seed)
    free = [(i, j) for i in range(ns) for j in range(ms) if (i, j) not in near]
    rng.shuffle(free)
    n_other = n_prestalk + n_prespore
    if n_other > len(free) - 0:
        raise ValueError("too many cells for lattice")
    kinds = [PRESTALK] * n_prestalk + [PRESPORE] * n_prespore
    rng.shuffle(kinds)
    placements = [(s, AUTO) for s in auto_slots] + list(zip(free[:n_other], kinds))
    return placements, (ci, cj)


def build_aggregation_scene(*, lattice=LATTICE, seed=1, params=None,
                            n_prestalk=12, n_prespore=48, n_autocycling=4,
                            period=PERIOD, gated=True, pace=True):
    """Return (world, excitable_field, wavefront_chemotaxis, cell_ids_by_type)."""
    nx, ny, nz = lattice
    params = params or CampParams.from_bands_yaml()
    w = World((nx, ny, nz), "noflux", 6, TEMP)
    ef = ExcitableField.create(w, "camp", params, a=params.a_relay)
    placements, (ci, cj) = _placements(lattice, seed, n_prestalk, n_prespore,
                                       n_autocycling)
    ids = {AUTO: [], PRESTALK: [], PRESPORE: []}
    for (i, j), t in placements:
        cid = w.add_cell(t, V_TARGET, LAMBDA_V, S_TARGET, LAMBDA_S)
        x0, y0 = ORIGIN + i * PITCH, ORIGIN + j * PITCH
        w.seed_block(cid, x0, y0, 0, x0 + BLOCK[0], y0 + BLOCK[1], BLOCK[2])
        ids[t].append(cid)
    for a in range(6):
        for b in range(a, 6):
            w.set_contact(a, b, _J(a, b))
    w.finalize(seed)
    cx, cy = ORIGIN + ci * PITCH + BLOCK[0] // 2, ORIGIN + cj * PITCH + BLOCK[1] // 2
    if pace:  # pace=False: no_wave negative control (no cAMP source at all)
        for z in range(BLOCK[2]):
            ef.pacemaker((cx, cy, z), period=period, radius=3)
    wcs = [WavefrontChemotaxis(w, ef, params, responsive_type=r, refractory_type=f,
                               lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=ids[t], gated=gated)
           for t, r, f in ((PRESTALK, PRESTALK, PRESTALK_REFR),
                           (PRESPORE, PRESPORE, PRESPORE_REFR))]
    return w, ef, _Chemotaxis(w, ef, wcs, ids, (cx, cy)), ids


class _Chemotaxis:
    """Drives one shared field step + both kinds' gates + one CPM step."""

    def __init__(self, world, ef, wcs, ids, centre):
        self.world, self.ef, self.wcs, self.ids, self.centre = world, ef, wcs, ids, centre

    def step(self):
        self.ef.step()
        for wc in self.wcs:
            wc.gate()
        self.world.step(1)


def aggregation_metrics(world, ids, centre, r_core=8.0):
    """Honest directional metrics from the real simulator state.

    mean_dist: mean xy distance of prestalk+prespore centres-of-mass to the
        centre column (streaming inward => decreases).
    core_density: fraction of the lattice voxels in the central column
        (xy radius <= r_core, all z) occupied by any cell (mound => increases).
    core_zextent: highest occupied z layer + 1 within that column (piling up).
    n_core: number of chemotactic cells whose COM is within r_core.
    """
    coms = world.cell_coms()
    cx, cy = centre
    mov = ids[PRESTALK] + ids[PRESPORE]
    d = np.array([np.hypot(coms[i][0] - cx, coms[i][1] - cy) for i in mov])
    nx, ny, nz = world.dims()
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    col = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r_core ** 2
    occ = (owner > 0)[:, col]            # (nz, n_col_sites)
    layers = np.nonzero(occ.any(axis=1))[0]
    return {"mean_dist": float(d.mean()),
            "core_density": float(occ.mean()),
            "core_zextent": int(layers.max() + 1) if len(layers) else 0,
            "n_core": int((d <= r_core).sum())}
