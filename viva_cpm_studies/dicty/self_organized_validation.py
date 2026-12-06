"""Validation gate for the self-organized excitable cAMP medium (Stage 1).

Two checks, reported as numbers (not tuned to a target):

(a) STATIC FIELD TEST -- do waves self-organize from the autocycling nuclei and
    radiate outward with NO external pacemaker and NO cells moving? Build the
    self-organized aggregation scene, freeze the cells (never call world.step), step
    only the field, and measure the emergent period at the centre and the arrival
    time of the wave at increasing radius (outward propagation => later arrival +
    finite speed).

(b) AGGREGATION TEST -- wired into the moving-cell scene (self-organized ON), do the
    self-organized waves still DRIVE aggregation the way study #1's pacemaker did?
    Reuse study #1's metrics (occupancy gain, z-extent, developmental stages, wave
    period). Report the emergent period vs the pacemaker's 1200 MCS.

  python -m viva_cpm_studies.dicty.self_organized_validation [--seed 1]
"""
from __future__ import annotations

import argparse

import numpy as np

from . import savill_metrics as M
from .savill_aggregation import build_aggregation_scene
from .savill_run import summarise


def validate_static(*, seed=1, mcs=6000, sample_every=4, radii=(0, 4, 8, 12, 16)):
    """(a) Self-organizing waves in a frozen field. Returns the emergent period at
    centre, per-radius first-arrival time + mean cАМП, and whether arrival time
    rises monotonically with radius (outward radiation)."""
    w, ef, chem, ids = build_aggregation_scene(seed=seed, self_organized=True)
    cx, cy = chem.centre
    nx, ny, nz = w.dims()
    z = 1  # inside the seeded-cell band (z 0..2)
    sites = [ef.site(min(cx + r, nx - 1), cy, z) for r in radii]
    centre_site = ef.site(cx, cy, z)
    series = {r: [] for r in radii}
    centre = []
    steps = []
    for k in range(mcs + 1):
        if k % sample_every == 0:
            c = np.asarray(w.field_conc(ef.field_idx))
            centre.append(float(c[centre_site]))
            for r, s in zip(radii, sites):
                series[r].append(float(c[s]))
            steps.append(k)
        if k < mcs:
            ef.step()                      # field only -- cells frozen
    centre = np.array(centre)
    steps_arr = np.array(steps)
    period = M.camp_wave_period(centre, (nx, ny, nz), (cx, cy, z),
                                sample_every=sample_every)
    # robust fallback for relaxation spikes: mean interval between suprathreshold
    # local maxima of the centre (oscillator) series.
    pk = np.nonzero((centre[1:-1] > centre[:-2]) & (centre[1:-1] >= centre[2:])
                    & (centre[1:-1] > 0.5))[0] + 1
    peak_period = float(np.diff(steps_arr[pk]).mean()) if len(pk) > 1 else float("nan")
    n_waves = int(len(pk))
    # the suprathreshold-peak period is robust for relaxation spikes; the half-range
    # crossing metric mis-fires on multi-scale self-organized signals, so prefer it.
    if np.isfinite(peak_period):
        period = peak_period
    # first arrival = first upward crossing of a fixed level at each radius
    level = 0.3
    arrival, meanc = {}, {}
    for r in radii:
        s = np.array(series[r])
        up = np.nonzero((s[:-1] < level) & (s[1:] >= level))[0]
        arrival[r] = int(steps[up[0] + 1]) if len(up) else None
        meanc[r] = float(s.mean())
    arr = [arrival[r] for r in radii if arrival[r] is not None]
    radiates = len(arr) >= 2 and all(b >= a for a, b in zip(arr, arr[1:])) and arr[-1] > arr[0]
    return {"period_mcs": period, "peak_period_mcs": peak_period, "n_waves": n_waves,
            "arrival_mcs": arrival, "mean_c": meanc, "radii": list(radii),
            "radiates": bool(radiates), "c_amp": float(centre.max() - centre.min()),
            "c_max_far": float(np.max(series[radii[-1]]))}


def validate_aggregation(*, seed=1, mcs=6000):
    """(b) Self-organized waves driving the moving-cell aggregation scene. Returns
    study #1's summarise() metrics (occupancy gain, z-extent, emergent wave period,
    developmental stages) under self_organized=True."""
    from .savill_run import run_condition
    r = run_condition("baseline", mcs=mcs, seed=seed, self_organized=True)
    s = summarise(r)
    return {"occupancy": s["occ"], "zextent": s["zextent"], "dist": s["dist"],
            "wave_period_min": s["wave_period_min"], "stages": s["stages"],
            "mean_vol_frac": s["mean_vol_frac"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--static-mcs", type=int, default=6000)
    ap.add_argument("--agg-mcs", type=int, default=6000)
    ap.add_argument("--skip-agg", action="store_true")
    a = ap.parse_args(argv)
    st = validate_static(seed=a.seed, mcs=a.static_mcs)
    print(f"[static s{a.seed}] self-organized period {st['period_mcs']:.0f} MCS "
          f"({st['period_mcs']*0.3/60:.2f} min) | n_waves {st['n_waves']} | c amplitude {st['c_amp']:.2f} | "
          f"radiates {st['radiates']} | arrival(MCS) by radius {st['arrival_mcs']} | "
          f"mean c by radius {{{', '.join(f'{r}:{st['mean_c'][r]:.2f}' for r in st['radii'])}}}",
          flush=True)
    if not a.skip_agg:
        ag = validate_aggregation(seed=a.seed, mcs=a.agg_mcs)
        print(f"[agg s{a.seed}] occupancy {ag['occupancy'][0]:.3f}->{ag['occupancy'][1]:.3f} "
              f"(gain {ag['occupancy'][2]:+.3f}) | zext {ag['zextent'][0]:.1f}->{ag['zextent'][1]:.1f} "
              f"| mean_dist {ag['dist'][0]:.1f}->{ag['dist'][1]:.1f} | emergent period "
              f"{ag['wave_period_min']:.2f} min (pacemaker was 6.00 min / 1200 MCS) | "
              f"stages {ag['stages']} | vol {ag['mean_vol_frac']:.2f}V", flush=True)


if __name__ == "__main__":
    main()
