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

from .scenes import (
    MCS, MIN_STREAM, NX, NY, PERIOD, REFR, RESP, TEMP,
    build_streaming_scene, net_displacement_toward_pacemaker)

SMOKE_MCS = MCS          # Task-4 streaming run length (shared with scenes.py)

__all__ = ["run_streaming_smoke", "SMOKE_MCS", "MIN_STREAM", "PERIOD", "TEMP",
           "RESP", "REFR"]


def run_streaming_smoke(*, mcs: int = SMOKE_MCS, seed: int = 1,
                        lattice=(NX, NY)) -> dict:
    """Run the shared pacemaker + chemotactic-patch scene for `mcs` MCS.

    `streaming_metric` = net_displacement_toward_pacemaker (positive =
    streaming toward the pacemaker at x=0).
    """
    _, _, wc, _ = build_streaming_scene(seed=seed, lattice=lattice)
    traj = wc.run(mcs)
    return {"streaming_metric": net_displacement_toward_pacemaker(traj),
            "centroid_trajectory": traj}
