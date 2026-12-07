"""Signal-gated-motility (M1) tests.

Engine-seam finding (Task 1): viva-cpm ``World`` exposes NO per-cell/per-type
temperature or copy-acceptance hook (``temperature`` is a constructor-only global),
and -- verified here in spirit -- contact energies are LOCKED at ``finalize`` (a
post-finalize ``set_contact`` is a no-op). So the motility seam is Python-side: a cell
OFF the cAMP wavefront is switched to a stiff QUIESCENT type (contacts registered
pre-finalize) whose near-frozen boundary suppresses its motility; a cell ON the
wavefront keeps normal motility + chemotaxis. The gate reads ONLY the local cAMP state
(``WavefrontChemotaxis`` c>c_th and v<r_th), identical for every cell in both arms.

Tests:
- ``test_default_path_byte_identical`` -- signal_gated=False == pre-change build (Task 1).
- ``test_no_wave_is_static`` -- gating ON, oscillator OFF: tissue stays static.
- ``test_waves_drive_surges`` -- gating ON, oscillator ON: motility surges, wave-locked.
- ``test_gating_on_changes_dynamics`` -- ON diverges from OFF (gating actually bites;
  replaces Task 1's now-obsolete inert-flag pin).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

from viva_cpm_studies.dicty.savill_aggregation import (AUTO, PRESPORE, PRESTALK,
                                                       build_aggregation_scene)

# ---- Task 1 byte-identity baseline (commit 05bbba3) ----------------------------
BASELINE_SEED = 1
BASELINE_STEPS = 150
BASELINE_SNAPSHOT_SHA256 = (
    "2f16bd636a847c43b71b7751d35a73313707220fe1ba62adea823574e1669914")
BASELINE_COMS_SHA256 = (
    "f1ea1de0dfb0928141a4347446220321f1486165ddae2426a7fa7daf597d4370")


def _hashes(signal_gated):
    w, ef, chem, _ = build_aggregation_scene(
        seed=BASELINE_SEED, self_organized=True, gated=True, signal_gated=signal_gated)
    for _ in range(BASELINE_STEPS):
        chem.step()
    snap = np.asarray(w.snapshot()).astype(np.int64)
    coms = np.asarray(w.cell_coms())
    return (hashlib.sha256(snap.tobytes()).hexdigest(),
            hashlib.sha256(np.round(coms, 6).tobytes()).hexdigest())


def test_default_path_byte_identical():
    """signal_gated=False (default) reproduces the pre-change snapshot exactly."""
    snap_hash, coms_hash = _hashes(signal_gated=False)
    assert snap_hash == BASELINE_SNAPSHOT_SHA256, "default-path snapshot changed"
    assert coms_hash == BASELINE_COMS_SHA256, "default-path COMs changed"


# ---- Task 2 signal-gated-motility behaviour ------------------------------------
# Per-50-MCS boundary (occupancy-envelope) churn of the signal-gated tissue plus the
# gated-cell COM, over a short self-organized run; oscillator ON (waves) vs OFF.
RUN_STEPS = 800
WINDOW = 50
SETTLE_WINDOWS = 1       # drop the first window: cells relax from seeded blocks in BOTH
                         # arms identically (field still ~0), not a signal-driven motion.
SEED = 1


@lru_cache(maxsize=4)
def _run(osc, steps=RUN_STEPS, window=WINDOW, seed=SEED):
    """Return (per-window occupancy churn, per-window field amplitude, gated-cell COM
    displacement) for a self-organized, signal_gated=True run. ``osc`` ON = waves; OFF
    = the no-oscillation control (same world, oscillator nucleus set non-excitable --
    a change to the cAMP source only, NOT to the gating rule)."""
    w, ef, chem, ids = build_aggregation_scene(
        seed=seed, self_organized=True, gated=True, signal_gated=True)
    if not osc:
        ef.type_a[AUTO] = ef.params.a_relay          # oscillator OFF -> field never fires
    gated_ids = ids[PRESTALK] + ids[PRESPORE]         # the signal-gated (motile) tissue
    gcom = lambda: np.asarray(w.cell_coms())[gated_ids].mean(axis=0)
    occ = lambda: (np.asarray(w.snapshot()) > 0)
    prev, c0 = occ(), gcom()
    wins, amps, acc = [], [], 0
    for k in range(steps):
        chem.step()
        cur = occ(); acc += int((cur != prev).sum()); prev = cur
        if (k + 1) % window == 0:
            wins.append(acc); acc = 0
            amps.append(float(np.asarray(w.field_conc(ef.field_idx)).max()))
    return tuple(wins), tuple(amps), float(np.linalg.norm(gcom() - c0))


def test_no_wave_is_static():
    """Gating ON + oscillator OFF: no wavefront ever forms, so every cell stays
    quiescent and the tissue is effectively static -- low, flat boundary churn and a
    small gated-cell COM displacement."""
    wins, amps, disp = _run(False)
    post = wins[SETTLE_WINDOWS:]
    assert max(amps) < 0.2, f"no-wave arm should never fire; got max amp {max(amps)}"
    assert max(post) < 600, f"no-wave churn should stay near background; peak {max(post)}"
    assert np.mean(post) < 350, f"no-wave mean churn too high: {np.mean(post):.0f}"
    assert disp < 2.0, f"no-wave tissue COM should barely move; moved {disp:.2f}"


def test_waves_drive_surges():
    """Gating ON + oscillator ON: motility occurs in a wave-locked surge -- churn
    rises far above the no-wave background and peaks when the wavefront has arrived."""
    w0, _, _ = _run(False)
    w1, amps1, _ = _run(True)
    post0, post1 = w0[SETTLE_WINDOWS:], w1[SETTLE_WINDOWS:]
    assert max(post1) > 3 * max(post0), (
        f"waves surge ({max(post1)}) not clearly above no-wave peak ({max(post0)})")
    assert sum(post1) > 2.5 * sum(post0), (
        f"waves total motion ({sum(post1)}) not clearly above no-wave ({sum(post0)})")
    # wave-locked: the peak-churn window coincides with an arrived wave (high amp).
    kpeak = SETTLE_WINDOWS + int(np.argmax(post1))
    assert amps1[kpeak] > 0.5, (
        f"peak churn window amp {amps1[kpeak]:.2f} -- surge not locked to the wavefront")


def test_gating_on_changes_dynamics():
    """Gating ON diverges from OFF (the mechanism bites). Replaces Task 1's inert-flag
    pin, which asserted ON==OFF before the mechanism existed."""
    assert _hashes(signal_gated=True) != _hashes(signal_gated=False)
