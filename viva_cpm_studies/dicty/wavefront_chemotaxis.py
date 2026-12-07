"""Wavefront-gated chemotactic streaming (Maree-style field-threshold gate).

A cell chemotaxes up the local cAMP gradient ONLY while the field at the cell
satisfies  c > c_th  AND  refractory v < r_th  (the rising wavefront). Otherwise
chemotaxis is off (back of wave / refractory / resting). Implemented by toggling
each amoeba's CPM cell type between `responsive_type` (chemotaxis strength
lambda_chemo) and `refractory_type` (strength 0) once per MCS.

Per-cell local state: c = world.field_mean_at_cell (mean over the cell's pixels);
v = mean of the medium's site-indexed refractory array `ef.v` over the same
pixels (pixels from world.snapshot(), site index = x + y*nx + z*nx*ny).

`gated=False` is the knockout control: cells are always responsive and chase
the whole wave including its back, so the front's pull toward the source is outweighed by the back's push
away: the net REVERSES (outward) rather than cancelling.
"""
from __future__ import annotations

import numpy as np

# Tuned for the viva-cpm lattice (T=4, 6x6-site cells, 100x24 lattice): the
# published Maree mu=200 uses a different H scaling and is NOT assumed to carry
# over. 500 gives clear streaming; the net is insensitive above ~200
# (see task-4 report). Matching the paper's streaming velocity is study #1.
DEFAULT_LAMBDA_CHEMO = 500.0


class WavefrontChemotaxis:
    def __init__(self, world, ef, params, *, responsive_type, refractory_type,
                 lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=None, gated=True):
        self.world, self.ef, self.params = world, ef, params
        self.responsive_type, self.refractory_type = responsive_type, refractory_type
        self.lambda_chemo, self.gated = lambda_chemo, gated
        self.cell_ids = None if cell_ids is None else list(cell_ids)
        world.set_chemotaxis(ef.field_idx, responsive_type, lambda_chemo)
        world.set_chemotaxis(ef.field_idx, refractory_type, 0.0)

    def _chemotactic_ids(self):
        if self.cell_ids is not None:
            return self.cell_ids
        types = self.world.cell_types()
        return [i for i, t in enumerate(types)
                if t in (self.responsive_type, self.refractory_type)]

    def cell_state(self):
        """{cell_id: (c_mean, v_mean)} for the chemotactic cells."""
        ids = self._chemotactic_ids()
        owner = np.asarray(self.world.snapshot())
        order = np.argsort(owner, kind="stable")
        sorted_owner = owner[order]
        out = {}
        for cid in ids:
            lo = np.searchsorted(sorted_owner, cid, "left")
            hi = np.searchsorted(sorted_owner, cid, "right")
            sites = order[lo:hi]
            v = float(self.ef.v[sites].mean()) if len(sites) else 0.0
            out[cid] = (self.world.field_mean_at_cell(self.ef.field_idx, cid), v)
        return out

    def gate(self):
        p = self.params
        for cid, (c, v) in self.cell_state().items():
            on = (not self.gated) or (c > p.c_th and v < p.r_th)
            self.world.set_cell_type(
                cid, self.responsive_type if on else self.refractory_type)

    def step(self):
        self.ef.step()
        self.gate()
        self.world.step(1)

    def centroid(self):
        coms = self.world.cell_coms()
        pts = np.array([coms[i] for i in self._chemotactic_ids()], dtype=float)
        return tuple(pts.mean(axis=0))

    def run(self, mcs):
        out = []
        for _ in range(mcs):
            self.step()
            out.append(self.centroid())
        return out
