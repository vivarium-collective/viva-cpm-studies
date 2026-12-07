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
- ``test_gating_on_still_aggregates`` -- prerequisite gate (Task 3): with gating ON
  (waves ON) a dense 3D mound must still form, within a stated tolerance of the
  ungated mound, so a wave-driven-culmination study built on this is not vacuous.

quiescent_j calibration (Task 3). quiescent_j is kept at the module default 40.
A downward sweep (seed 1: J in {5,10,20,30,35,40}; gated mound vs no-wave static
churn, rebuilding the world per J because contacts lock at finalize) showed J<40
does NOT improve the gated mound -- core n_core stays 5-7 at N=3000 for J in 20..40 --
while lowering J erodes ``test_no_wave_is_static``'s margin: the no-wave mean-window
churn rises 233 (J=40) -> 326 (J=30) / 336 (J=35) toward the <350 bound, and J<=20
fails it outright (mean 360+ at J=20; 1091 at J=10; 2350 at J=5). The gated mound is
wave-count / time-limited, not suppression-limited, so J=40 is the LEAST suppression
that still forms a mound AND keeps the no-wave arm static.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

from viva_cpm_studies.dicty.savill_aggregation import (AUTO, PRESPORE, PRESTALK,
                                                       aggregation_metrics,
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


# ---- Task 3 gating-ON aggregation sanity (prerequisite gate) -------------------
AGG_STEPS = 6000
# Initial scene (both arms identical: a sparse ground monolayer) and the recorded
# ungated (signal_gated=False) self-organized mound, seed 1, measured at AGG_STEPS.
# The byte-identity test above pins the default path, so the ungated baseline is
# stable; recording it here lets this gate build only the gated arm (one ~2-min run).
INIT_CORE_DENSITY = 0.0742
UNGATED_MOUND = {"mean_dist": 8.31, "core_density": 0.2823, "core_zextent": 9,
                 "n_core": 30}
# Tolerance: gating suppresses between-wave motility, so the gated mound forms more
# slowly and a little looser -- but it must still be a DENSE 3D mound. At seed 1 /
# AGG_STEPS the gated arm reaches core_density 0.132 (1.78x the initial monolayer),
# n_core 12, zext 7, mean_dist 12.7 (streamed inward from 18.5). Require >= 40% of
# the ungated core density and >= 1/3 of its core cell count, with absolute 3D-mound
# floors (multilayer core, clearly denser than the starting monolayer).
AGG_CORE_DENSITY_FRAC = 0.40
AGG_N_CORE_FRAC = 1.0 / 3.0


def test_gating_on_still_aggregates():
    """Gating ON (waves ON) must still build a dense 3D mound -- the prerequisite for
    a wave-driven-culmination study. Compactness (core_density), piling (core_zextent),
    recruitment (n_core) and inward streaming (mean_dist) all cross real-mound floors
    and land within tolerance of the recorded ungated mound. Quiescent_j = module
    default (40); see the module docstring for the downward calibration sweep."""
    from viva_cpm_studies.dicty.savill_aggregation import (QUIESCENT_J,
                                                           build_aggregation_scene)
    assert QUIESCENT_J == 40.0, f"calibration assumes quiescent_j=40; got {QUIESCENT_J}"
    w, ef, chem, ids = build_aggregation_scene(
        seed=SEED, self_organized=True, gated=True, signal_gated=True)
    for _ in range(AGG_STEPS):
        chem.step()
    m = aggregation_metrics(w, ids, chem.centre)
    # absolute 3D-mound floors: denser than the seeded monolayer, multilayer, recruited
    assert m["core_density"] > 1.5 * INIT_CORE_DENSITY, (
        f"gated core not denser than the initial monolayer: {m['core_density']:.3f}")
    assert m["core_zextent"] >= 6, f"gated mound not multilayer: zext {m['core_zextent']}"
    assert m["n_core"] >= 10, f"gated mound recruited too few cells: n_core {m['n_core']}"
    assert m["mean_dist"] < 15.0, (
        f"gated cells did not stream inward (18.5 init): mean_dist {m['mean_dist']:.2f}")
    # within tolerance of the ungated mound
    assert m["core_density"] >= AGG_CORE_DENSITY_FRAC * UNGATED_MOUND["core_density"], (
        f"gated core density {m['core_density']:.3f} below "
        f"{AGG_CORE_DENSITY_FRAC:.0%} of ungated {UNGATED_MOUND['core_density']}")
    assert m["n_core"] >= AGG_N_CORE_FRAC * UNGATED_MOUND["n_core"], (
        f"gated n_core {m['n_core']} below {AGG_N_CORE_FRAC:.0%} of ungated "
        f"{UNGATED_MOUND['n_core']}")
