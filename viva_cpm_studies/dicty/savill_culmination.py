"""Culmination (reverse-fountain) SPIKE — adds the two building blocks study #1
was missing, on top of the slug substrate (Marée & Hogeweg 2001 PNAS / 2002).

FEASIBILITY ONLY. The question is whether a reverse fountain EMERGES from the
provided four building blocks (periodic cAMP waves + wavefront chemotaxis +
differential adhesion are ALREADY in study #1; this file adds CELL
DIFFERENTIATION and ECM) — not whether we can tune one into existence. No forcing
term pushes the stalk down by hand: the counter-flow is expected to emerge from
the still-climbing prespore mass squeezing the differentiated, non-climbing
prestalk column downward (pressure-wave mechanism), with ECM anchoring the base.

WHAT THIS ADDS (both wired post-finalize onto a live mound world)

1. CELL DIFFERENTIATION (``differentiate``) — at culmination onset the aggregation
   cells are re-typed:
     prestalk (2/4)  -> STALK (6)        : loses chemotaxis (lambda_chemo = 0), strong
                                           self-cohesion -> coheres into a column; is
                                           displaced DOWN by the climbing prespore.
     the lowest-z prestalk cells -> PATHFINDER (9) : inactive tip (no chemotaxis),
                                           leads the stalk toward the substratum.
     prespore (3/5)  -> SPORE (7) + refractory twin (8) : KEEPS the wavefront
                                           chemotaxis (its own WavefrontChemotaxis),
                                           climbs the periodic waves toward the apex
                                           pacemaker -> moves UP into the spore head.
     autocycling (1) : unchanged (adhesion-wise a stalk-kind body cell).

2. ECM / slime (``_CulminationDriver`` deposition hook) — a secreted, NON-motile
   matrix type ECM (10). Stalk cells that reach the substratum "solidify": a STALK
   cell whose COM descends below ``ecm_z`` is re-typed to ECM, which has no
   chemotaxis, the strongest self-adhesion (rigid tube sheathing the stalk), and an
   extra downward anchoring potential (pins the base to the substratum). So ECM is
   DEPOSITED by the stalk as it descends and then CONSTRAINS it, as in the paper.

The apex pacemaker (periodic cAMP source) is placed above the body centre and
tracks it, so prespore chemotax UP toward it; the ``no_wave`` control simply clears
the pacemaker (field relaxes to rest), which is the paper's load-bearing control.

TYPE CODES (new, continue savill_aggregation's 0-5)
  6 STALK        7 SPORE (responsive)   8 SPORE (refractory twin)
  9 PATHFINDER   10 ECM

ADHESION / GRAVITY (modeling decisions; provenance theory/us, NOT paper numbers —
the paper states the differential-adhesion PRINCIPLE, homotypic < heterotypic and
high cell-medium J, and leaves exact J ambiguous). Lower J = stronger adhesion.
  stalk-kind cohesion (auto/stalk/pathfinder) J=2; ECM self J=1 (rigid tube),
  ECM-stalk J=2 (sheath); spore cohesion J=2 (rounded blob); stalk<->spore hetero
  J=4 (gentle sort, no destructive de-mix); ECM<->spore J=6. Cell-medium: ECM 4
  (wets substratum = anchors), pathfinder 5 (tip wets to lead), stalk/auto 6,
  spore 9 (head balls up, high surface tension). Uniform gravity is set ~0 for the
  culmination phase (so apex chemotaxis can lift the spore mass -- see
  culmination_run.CULM_GRAVITY); only deposited ECM carries an absolute downward
  anchor (ECM_ANCHOR). The reverse fountain must emerge from chemotactic lift +
  volume exclusion -- an honest feasibility test, not a forced lift.
"""
from __future__ import annotations

import numpy as np

from .savill_aggregation import AUTO, PRESPORE, PRESTALK
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

STALK, SPORE, SPORE_REFR, PATHFINDER, ECM = 6, 7, 8, 9, 10
TYPE_NAMES = {STALK: "stalk", SPORE: "spore", SPORE_REFR: "spore (gate off)",
              PATHFINDER: "pathfinder", ECM: "ECM"}

# adhesion (lower J = stronger); see module docstring for provenance.
# RE-SPIKE levers 1+2 (hold the cone together through differentiation, resist the
# gravity pancake): spore self-cohesion strengthened 3->2 (ties stalk cohesion) so
# the spore mass holds as a ROUNDED blob; heterotypic softened 6->4 and ECM<->spore
# 8->6 so the two lineages SORT gently instead of de-mixing destructively at the
# transition. The only differences from the aggregation-stage J are these two
# nudges (spore 3->2, hetero 6->4) -- a minimal, near-continuous adhesion change,
# not a hard reset. High spore-medium J=9 keeps spore surface tension high
# (gamma_spore = 9 - 0.5*2 = 8 -> balls up, does not spread).
J_STALK, J_ECM, J_SPORE, J_HETERO, J_ECM_SPORE = 2.0, 1.0, 2.0, 4.0, 6.0
J_MED = {STALK: 6.0, PATHFINDER: 5.0, ECM: 4.0, SPORE: 9.0, SPORE_REFR: 9.0,
         AUTO: 6.0}

N_PATHFINDER = 3          # inactive tip cells (lowest-z prestalk)
ECM_Z = 3.0               # a STALK cell with COM z below this deposits ECM
DEPOSIT_EVERY = 200       # MCS between ECM-deposition passes
REPOS_EVERY = 100         # MCS between apex-pacemaker repositionings
# ECM base anchoring: an ABSOLUTE downward pin on deposited ECM (independent of the
# global culmination gravity, which the re-spike sets to ~0 -- lever 4). Keeps the
# stalk base fixed to the substratum without a global gravity that re-flattens the
# body. max(global gravity, this) is used so it never weakens an intentional gravity.
ECM_ANCHOR = 0.75

_STALK_KIND = (AUTO, STALK, PATHFINDER)   # cohere as one body column


def _set_contacts(world):
    """Full adhesion matrix over the post-differentiation active types."""
    def put(a, b, j):
        world.set_contact(int(a), int(b), float(j))

    put(0, 0, 0.0)
    for t, j in J_MED.items():
        put(0, t, j)
    # stalk-kind cohesion (auto/stalk/pathfinder) + ECM sheath
    for i, a in enumerate(_STALK_KIND):
        for b in _STALK_KIND[i:]:
            put(a, b, J_STALK)
        put(a, ECM, J_STALK)
    put(ECM, ECM, J_ECM)
    # spore cohesion (responsive + refractory twin share the row)
    for a in (SPORE, SPORE_REFR):
        for b in (SPORE, SPORE_REFR):
            if a <= b:
                put(a, b, J_SPORE)
        for s in _STALK_KIND:
            put(s, a, J_HETERO)
        put(ECM, a, J_ECM_SPORE)


def _apex(world, body_ids):
    """(x, y, z_top) above the body centre: xy = body COM, z = max occupied z."""
    coms = np.asarray(world.cell_coms())
    nx, ny, nz = world.dims()
    bx = int(round(np.clip(coms[body_ids, 0].mean(), 0, nx - 1)))
    by = int(round(np.clip(coms[body_ids, 1].mean(), 0, ny - 1)))
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)
    occ_z = np.nonzero(owner.any(axis=(1, 2)))[0]
    z_top = int(occ_z.max()) if len(occ_z) else nz - 1
    return bx, by, z_top


def differentiate(world, ef, ids, *, gravity_strength, pace, period,
                  n_pathfinder=N_PATHFINDER, gated=True):
    """Re-type the aggregation cells into stalk / pathfinder / spore / (ECM later)
    and wire the culmination-stage energetics. Returns a ``_CulminationDriver``.

    ``ids`` is the build-time {AUTO/PRESTALK/PRESPORE: [cell_id,...]} map. The
    returned driver tracks the prestalk-derived ("stalk lineage": stalk +
    pathfinder + deposited ECM) and prespore-derived ("spore lineage") id sets for
    the metrics. ``pace=False`` is the no_wave control (pacemaker cleared)."""
    f = ef.field_idx
    coms = np.asarray(world.cell_coms())
    prestalk = list(ids[PRESTALK])
    prespore = list(ids[PRESPORE])
    # pathfinder = the lowest-z prestalk cells (poised to lead the tip down)
    order = sorted(prestalk, key=lambda c: coms[c, 2])
    path_ids = order[:n_pathfinder]
    stalk_ids = order[n_pathfinder:]
    for c in stalk_ids:
        world.set_cell_type(c, STALK)
    for c in path_ids:
        world.set_cell_type(c, PATHFINDER)
    for c in prespore:
        world.set_cell_type(c, SPORE)
    # chemotaxis: only spore climbs; stalk lineage + ECM are inactive
    for t in (STALK, PATHFINDER, ECM):
        world.set_chemotaxis(f, t, 0.0)
    _set_contacts(world)
    # gravity: uniform -z on every lineage (the re-spike sets this ~0 so apex
    # chemotaxis can LIFT the spore mass -- lever 4); deposited ECM gets an absolute
    # downward anchor regardless, so the stalk base stays pinned to the substratum.
    g = float(gravity_strength)
    for t in (AUTO, STALK, PATHFINDER, SPORE, SPORE_REFR):
        world.set_external_potential(t, 0.0, 0.0, -g)
    world.set_external_potential(ECM, 0.0, 0.0, -max(g, ECM_ANCHOR))
    # the prespore cells keep the wavefront chemotaxis, now on the SPORE twins
    spore_wc = WavefrontChemotaxis(world, ef, ef.params, responsive_type=SPORE,
                                   refractory_type=SPORE_REFR,
                                   lambda_chemo=DEFAULT_LAMBDA_CHEMO,
                                   cell_ids=prespore, gated=gated)
    drv = _CulminationDriver(world, ef, spore_wc,
                             stalk_ids=list(stalk_ids) + list(path_ids),
                             spore_ids=list(prespore), auto_ids=list(ids[AUTO]),
                             pace=pace, period=int(period))
    drv.reposition_pacemaker()
    return drv


class _CulminationDriver:
    """One field step + spore gate + periodic ECM deposition + one CPM step.

    stalk_ids / spore_ids are the prestalk- / prespore-DERIVED lineages (fixed at
    onset; ECM deposited from stalk stays in the stalk lineage for the metrics)."""

    def __init__(self, world, ef, spore_wc, *, stalk_ids, spore_ids, auto_ids,
                 pace, period):
        self.world, self.ef, self.spore_wc = world, ef, spore_wc
        self.stalk_ids = list(stalk_ids)      # STALK + PATHFINDER (+ later ECM)
        self.spore_ids = list(spore_ids)
        self.auto_ids = list(auto_ids)
        self.ecm_ids = []
        self.pace, self.period = pace, int(period)
        self.t = 0

    def _body_ids(self):
        return self.stalk_ids + self.spore_ids + self.auto_ids

    def reposition_pacemaker(self):
        """Place the periodic cAMP source above the body centre (or clear it for
        the no_wave control). Prespore chemotax UP toward it."""
        if not self.pace:
            self.ef._pacemakers = []
            return
        x, y, z_top = _apex(self.world, self._body_ids())
        _, _, nz = self.world.dims()
        zs = [z for z in range(max(0, z_top - 2), min(nz, z_top + 1))] or [nz - 1]
        self.ef._pacemakers = [((x, y, z), self.period, 3, 1.0) for z in zs]

    def deposit_ecm(self):
        """Stalk cells that have reached the substratum solidify into ECM."""
        coms = np.asarray(self.world.cell_coms())
        newly = [c for c in self.stalk_ids
                 if c not in self.ecm_ids
                 and self.world.cell_types()[c] == STALK
                 and coms[c, 2] < ECM_Z]
        for c in newly:
            self.world.set_cell_type(c, ECM)
            self.ecm_ids.append(c)

    def step(self):
        if self.pace and self.t % REPOS_EVERY == 0:
            self.reposition_pacemaker()
        self.ef.step()
        self.spore_wc.gate()
        if self.t % DEPOSIT_EVERY == 0:
            self.deposit_ecm()
        self.world.step(1)
        self.t += 1
