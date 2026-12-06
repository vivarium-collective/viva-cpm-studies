"""Shared Dictyostelium streaming scene: the single source of truth.

Pacemaker line at x=0, a 5x3 patch of chemotactic cells (6x6-site blocks) at the
far edge of an (NX, NY) lattice. Study composites fork THIS scene; the smoke
runner and the Task-4 tests import it rather than re-defining it.

Sign convention (ONE, everywhere): `net_displacement_toward_pacemaker` is
positive when the centroid moves toward the pacemaker at x=0.
"""
from __future__ import annotations

from viva_cpm.cpm_core import World

from .camp_kinetics import CampParams
from .excitable_field import ExcitableField
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

NX, NY = 100, 24
MCS = 3000                # streaming run length
MIN_STREAM = 6.0          # sites; streaming threshold (no-wave noise ~3)
PERIOD = 1200             # pacemaker period (MCS)
TEMP = 4.0
RESP, REFR = 1, 2


def build_streaming_scene(*, gated: bool = True, pace: bool = True,
                          seed: int = 1, lattice=(NX, NY), params=None):
    """Return (world, excitable_field, WavefrontChemotaxis, cell_ids)."""
    nx, ny = lattice
    params = params or CampParams.from_bands_yaml()
    w = World((nx, ny, 1), "noflux", 1, TEMP)
    ef = ExcitableField.create(w, "camp", params, a=params.a_relay)
    ids = []
    for i in range(5):
        for j in range(3):
            cid = w.add_cell(RESP, 36.0, 2.0, 24.0, 0.5)
            x0, y0 = nx - 40 + i * 7, 2 + j * 7
            w.seed_block(cid, x0, y0, 0, x0 + 6, y0 + 6, 1)
            ids.append(cid)
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            w.set_contact(a, b, 8.0 if (a == 0 or b == 0) else 4.0)
    w.set_contact(1, 1, 2.0)
    w.finalize(seed)
    if pace:
        for y in range(ny):
            ef.pacemaker((0, y, 0), period=PERIOD)
    wc = WavefrontChemotaxis(w, ef, params, responsive_type=RESP,
                             refractory_type=REFR,
                             lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=ids,
                             gated=gated)
    return w, ef, wc, ids


def net_displacement_toward_pacemaker(trajectory) -> float:
    """Net x-displacement (sites) of a centroid trajectory toward the pacemaker
    at x=0. Positive = toward the pacemaker (streaming); 0.0 if empty."""
    if not trajectory:
        return 0.0
    return float(trajectory[0][0] - trajectory[-1][0])
