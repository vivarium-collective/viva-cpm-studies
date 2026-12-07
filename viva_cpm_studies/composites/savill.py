"""process-bigraph composite factory for the Savill & Hogeweg (1997) study.

Wraps the real Rust CPM engine (``viva_cpm.processes.cpm_process.CPMProcess``) on
the differential-adhesion substrate of the aggregation scene — the same cells,
target volumes and contact energies the runner uses
(``viva_cpm_studies.dicty.savill_aggregation``, via the shared ``_placements`` +
``_J``).

Honest scope: this composite is the CPM *substrate* only. The full Savill
mechanism adds an excitable cAMP medium (``ExcitableField``) stepped each MCS from
a central pacemaker, plus wavefront-gated chemotaxis — a field *injection* the
``CPMProcess`` port set does not expose, so it runs in the study's runner
(``viva_cpm_studies.dicty.savill_run``), which produces the canonical aggregation
run and the movie. Running THIS composite in the dashboard exercises the
adhesion/volume substrate alone; it does not aggregate on its own (that is exactly
the study's no-wave control). The aggregation result lives in the study's ``runs``
and embedded movie.
"""
from __future__ import annotations

from process_bigraph.composite_generator import composite_generator

from ..dicty import savill_aggregation as sa

CPM_ADDR = "local:!viva_cpm.processes.cpm_process.CPMProcess"


def build_spec(seed=1, lattice=sa.LATTICE, n_prestalk=12, n_prespore=48,
               n_autocycling=4):
    """A load_world spec for the Savill adhesion substrate (same cells as the runner)."""
    nx, ny, nz = lattice
    placements, _ = sa._placements(lattice, seed, n_prestalk, n_prespore, n_autocycling)
    cells = []
    for (i, j), t in placements:
        x0, y0 = sa.ORIGIN + i * sa.PITCH, sa.ORIGIN + j * sa.PITCH
        cells.append({
            "type": int(t),
            "target_volume": float(sa.V_TARGET),
            "lambda_volume": float(sa.LAMBDA_V),
            "target_surface": 0.0, "lambda_surface": 0.0,
            "seed_block": [int(x0), int(y0), 0,
                           int(x0 + sa.BLOCK[0]), int(y0 + sa.BLOCK[1]), int(sa.BLOCK[2])],
        })
    contact = [{"a": a, "b": b, "j": float(sa._J(a, b))}
               for a in range(6) for b in range(a, 6)]
    return {
        "potts": {"dims": [nx, ny, nz], "boundary": "noflux",
                  "neighbor_order": 2, "temperature": float(sa.TEMP), "seed": int(seed)},
        "cells": cells,
        "contact": contact,
    }


def composite_document(seed=1):
    """A process-bigraph composite document embedding the real CPM engine."""
    return {
        "cpm": {
            "_type": "process",
            "address": CPM_ADDR,
            "config": {"spec": build_spec(seed=seed), "mcs_per_update": 4},
            "inputs": {"fates": ["fates"]},
            "outputs": {
                "volumes": ["volumes"],
                "types": ["types"],
                "positions": ["positions"],
                "field_at_cell": ["field_at_cell"],
            },
        },
        "fates": {},
    }


@composite_generator(
    name="savill", default_n_steps=25,
    parameters={
        "seed": {"type": "integer", "default": 1,
                 "description": "RNG seed for the deterministic cell layout"},
    },
    description=("Savill & Hogeweg (1997) aggregation CPM substrate (differential "
                 "adhesion + volume on the real CPMProcess). The full excitable-cAMP "
                 "mechanism runs in the study runner savill_run; see the study's runs "
                 "and embedded movie for the aggregation result."))
def savill(core=None, seed=1):
    return composite_document(int(seed))
