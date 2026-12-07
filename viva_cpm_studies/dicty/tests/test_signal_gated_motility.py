"""Signal-gated-motility (M1) regression tests.

Task 1 is the feasibility checkpoint: the viva-cpm engine exposes NO per-cell or
per-type temperature / copy-acceptance hook (``temperature`` is a constructor-only
global), so the chosen motility seam is the Python-side ``_Chemotaxis`` step listener
(``_Chemotaxis._gate_motility``), keyed on the local cAMP state. The load-bearing
guarantee for Task 1 is that the flag is a strict NO-OP when off: the default
self-organized path (and hence the pacemaker / study-#1 path) is byte-identical to the
pre-change build. The gating MECHANISM itself lands in a later task; here we only prove
the inert default.
"""
from __future__ import annotations

import hashlib

import numpy as np

from viva_cpm_studies.dicty.savill_aggregation import build_aggregation_scene

# Captured from the pre-change build (commit 05bbba3): self-organized aggregation,
# lattice (48,48,28) [default], seed 1, 150 MCS. If this hash changes, the default
# motility path is no longer byte-identical -- a regression in the opt-in flag.
BASELINE_SEED = 1
BASELINE_STEPS = 150
BASELINE_SNAPSHOT_SHA256 = (
    "2f16bd636a847c43b71b7751d35a73313707220fe1ba62adea823574e1669914")
BASELINE_COMS_SHA256 = (
    "f1ea1de0dfb0928141a4347446220321f1486165ddae2426a7fa7daf597d4370")


def _run(signal_gated):
    w, ef, chem, _ = build_aggregation_scene(
        seed=BASELINE_SEED, self_organized=True, gated=True,
        signal_gated=signal_gated)
    for _ in range(BASELINE_STEPS):
        chem.step()
    snap = np.asarray(w.snapshot()).astype(np.int64)
    coms = np.asarray(w.cell_coms())
    return (hashlib.sha256(snap.tobytes()).hexdigest(),
            hashlib.sha256(np.round(coms, 6).tobytes()).hexdigest())


def test_default_path_byte_identical():
    """signal_gated=False (the default) reproduces the pre-change snapshot exactly."""
    snap_hash, coms_hash = _run(signal_gated=False)
    assert snap_hash == BASELINE_SNAPSHOT_SHA256, (
        f"default-path snapshot changed: {snap_hash} != {BASELINE_SNAPSHOT_SHA256}")
    assert coms_hash == BASELINE_COMS_SHA256, (
        f"default-path COMs changed: {coms_hash} != {BASELINE_COMS_SHA256}")


def test_flag_on_is_currently_inert():
    """Task 1: the seam is wired but inert, so signal_gated=True matches the default
    bit-for-bit. (This assertion is EXPECTED to change in Task 2, when the gating
    mechanism makes ON diverge from OFF; it pins the Task-1 no-op state.)"""
    assert _run(signal_gated=True) == _run(signal_gated=False)
