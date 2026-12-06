"""End-to-end streaming smoke: pacemaker cAMP wave + chemotactic cell patch.

WHY A RUNNER, NOT A composite_generator DOCUMENT
------------------------------------------------
`viva_cpm.processes.cpm_process.CPMProcess` exposes a `fates` input port and a
`field_at_cell` readout, but it runs diffusion + decay + secretion INTERNALLY.
It has NO port to inject the excitable reaction's per-site field deltas and NO
port to read the refractory variable `v`. The excitable medium (Task 3) and the
wavefront gate (Task 4) therefore cannot live inside a pure composite document
without a viva-cpm engine change. Instead the dynamics drive the real `World`
directly (`ExcitableField.step` -> `WavefrontChemotaxis.gate` -> `world.step`).

Downstream study plans: a future viva-cpm engine PR adding a field-injection
port and a refractory readout to CPMProcess would let studies run dicty dynamics
inside a pure composite. Until then, studies reuse this runner pattern.

Real engine and real Task 3/4/5 code; no mocks.
"""
from __future__ import annotations

from viva_cpm.cpm_core import World

from .camp_kinetics import CampParams
from .excitable_field import ExcitableField
from .trajectory_metrics import aggregate_centroid
from .wavefront_chemotaxis import (
    DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis)

SMOKE_MCS = 3000          # Task-4 streaming run length
MIN_STREAM = 6.0          # sites; Task-4 streaming threshold (no-wave noise ~3)
PERIOD = 1200             # pacemaker period (MCS), as Task 4
TEMP = 4.0
RESP, REFR = 1, 2


def run_streaming_smoke(*, mcs: int = SMOKE_MCS, seed: int = 1,
                        lattice=(100, 24)) -> dict:
    """Run the pacemaker + chemotactic-patch scene for `mcs` MCS.

    Pacemaker line at x=0; cells (5x3 blocks of 6x6 sites) start at the far
    edge. `streaming_metric` = net centroid displacement (sites) toward the
    pacemaker (positive = streaming toward it).
    """
    nx, ny = lattice
    params = CampParams.from_bands_yaml()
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
    for y in range(ny):
        ef.pacemaker((0, y, 0), period=PERIOD)
    wc = WavefrontChemotaxis(w, ef, params, responsive_type=RESP,
                             refractory_type=REFR,
                             lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=ids)
    traj = []
    for _ in range(mcs):
        wc.step()
        coms = w.cell_coms()
        traj.append(aggregate_centroid([coms[i] for i in ids]))
    metric = traj[0][0] - traj[-1][0] if traj else 0.0  # pacemaker at x=0
    return {"streaming_metric": float(metric), "centroid_trajectory": traj}
