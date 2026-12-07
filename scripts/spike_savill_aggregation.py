"""SPIKE: does the reduced 3D Savill scene aggregate directionally?

Prints metrics at the start/end (and windowed means) and an EXPRESSIBLE verdict;
writes a flipbook to workspace/foundation_movie/savill_spike.html.
Usage: python scripts/spike_savill_aggregation.py [mcs] [seed]
"""
import sys
import time
from pathlib import Path

import numpy as np

from viva_cpm.viz import capture_frames, cpm_flipbook
from viva_cpm_studies.dicty.savill_aggregation import (
    TYPE_NAMES, aggregation_metrics, build_aggregation_scene)

MCS = int(sys.argv[1]) if len(sys.argv) > 1 else 3600
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
STRIDE = 60
OUT = Path("workspace/foundation_movie/savill_spike.html")


def main():
    w, ef, wc, ids = build_aggregation_scene(seed=SEED)
    centre = wc.centre
    nz = w.dims()[2]
    series = []

    def step_fn(world):
        wc.step()
        if ef.t % 60 == 0:
            series.append((ef.t, aggregation_metrics(world, ids, centre)))

    series.append((0, aggregation_metrics(w, ids, centre)))
    t0 = time.time()
    frames = capture_frames(w, MCS, stride=STRIDE, step_fn=step_fn,
                            field_fn=lambda world: world.field_conc(ef.field_idx))
    print(f"ran {MCS} MCS in {time.time()-t0:.0f}s, seed {SEED}")
    for t, m in series[::5]:
        print(t, {k: round(v, 3) for k, v in m.items()})
    k = max(1, len(series) // 5)
    m0 = {key: np.mean([m[key] for _, m in series[:k]]) for key in series[0][1]}
    m1 = {key: np.mean([m[key] for _, m in series[-k:]]) for key in series[0][1]}
    ok = m1["mean_dist"] < m0["mean_dist"] and m1["core_density"] > m0["core_density"]
    print(f"mean_dist   {m0['mean_dist']:.2f} -> {m1['mean_dist']:.2f}")
    print(f"core_density {m0['core_density']:.3f} -> {m1['core_density']:.3f}")
    print(f"core_zextent {m0['core_zextent']:.2f} -> {m1['core_zextent']:.2f} (of nz={nz})")
    print(f"n_core       {m0['n_core']:.1f} -> {m1['n_core']:.1f}")
    print(f"EXPRESSIBLE: {str(ok).lower()}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fb = cpm_flipbook(frames, z=0, field_cmap="magma", field_label="cAMP",
                      type_names=TYPE_NAMES, title="Savill 1997 aggregation SPIKE")
    OUT.write_text(fb.to_html())
    print("movie:", OUT)


if __name__ == "__main__":
    main()
