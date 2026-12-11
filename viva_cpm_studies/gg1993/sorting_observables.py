"""A Step that derives differential-adhesion sorting observables from the 2-D
``type_field`` raster the CPM composite emits.

Why a Step on ``type_field`` (not the engine): the GG1993 sorting signatures are
study-specific, so they do not belong in the generic ``CPMProcess``; and they can
be read off the TYPE grid alone (no owner/sigma grid), so this needs no engine
change. Wiring it into the composite makes the observables part of the run's
emitted state, so a fresh session reads them through the connector's
``fetch_results`` and a Test grades them — "linked evaluation, no custom code"
(plan 2027 §1.5).

The three observables track the two behaviour-test signatures:
- ``heterotypic_fraction`` — of adjacent non-medium site pairs, the fraction that
  are light-dark. FALLS as like-type domains grow (the "mixed contact falls" one).
- ``light_surface_fraction`` — of non-medium sites touching medium (the colony
  surface), the fraction that are LIGHT. RISES toward 1 as light forms the outer
  monolayer.
- ``dark_interior_fraction`` — of DARK sites, the fraction not touching medium
  (buried). RISES toward 1 as dark forms the sorted core.
"""
import numpy as np
from process_bigraph import Step

from .types import MEDIUM, DARK, LIGHT


def _adjacent_to_medium(type_grid):
    """Boolean (ny, nx) mask: sites 4-adjacent to at least one medium site."""
    med = type_grid == MEDIUM
    adj = np.zeros_like(med)
    adj[:, :-1] |= med[:, 1:]
    adj[:, 1:] |= med[:, :-1]
    adj[:-1, :] |= med[1:, :]
    adj[1:, :] |= med[:-1, :]
    return adj


def sorting_observables(type_field):
    """Compute the three sorting observables from a (ny, nx) type raster."""
    tg = np.asarray(type_field, dtype=np.int64)
    if tg.ndim != 2:
        raise ValueError(f"type_field must be a 2-D (ny, nx) grid, got shape {tg.shape}")

    # Adjacent 4-neighbour site pairs (horizontal + vertical), as (N, 2) type pairs.
    h = np.stack([tg[:, :-1].ravel(), tg[:, 1:].ravel()], axis=1)
    v = np.stack([tg[:-1, :].ravel(), tg[1:, :].ravel()], axis=1)
    pairs = np.concatenate([h, v], axis=0)
    both_nonmedium = (pairs[:, 0] != MEDIUM) & (pairs[:, 1] != MEDIUM)
    nm = pairs[both_nonmedium]
    heterotypic = float((nm[:, 0] != nm[:, 1]).mean()) if len(nm) else 0.0

    adj_med = _adjacent_to_medium(tg)
    surface = (tg != MEDIUM) & adj_med
    light_surface = float((tg[surface] == LIGHT).mean()) if surface.any() else 0.0

    dark = tg == DARK
    dark_interior = float((dark & ~adj_med).sum() / dark.sum()) if dark.any() else 0.0

    return {
        "heterotypic_fraction": heterotypic,
        "light_surface_fraction": light_surface,
        "dark_interior_fraction": dark_interior,
    }


class SortingObservables(Step):
    """Reads ``type_field`` and emits the three GG1993 sorting observables."""

    config_schema = {}

    def inputs(self):
        return {"type_field": "array"}

    def outputs(self):
        # overwrite, not a bare float: a bare float store APPLIES as an additive
        # delta, so each tick would accumulate instead of replacing the fraction.
        return {
            "heterotypic_fraction": "overwrite[float]",
            "light_surface_fraction": "overwrite[float]",
            "dark_interior_fraction": "overwrite[float]",
        }

    def update(self, state, interval=None):
        tf = state.get("type_field")
        # The step can fire at t=0 before CPMProcess has populated type_field (an
        # empty/scalar default); skip until it is a real 2-D grid.
        if tf is None or np.asarray(tf).ndim != 2:
            return {}
        return sorting_observables(tf)
