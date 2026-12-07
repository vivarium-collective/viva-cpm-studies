"""Render a foundation movie of the Dictyostelium cAMP streaming scene.

Reuses the committed foundation scene (scenes.build_streaming_scene) + the real
engine, driven by WavefrontChemotaxis.step(), captured via viva_cpm.viz and
assembled into a standalone flipbook (cAMP-wave-gated chemotactic streaming:
the 5x3 patch of responsive cells migrating toward the pacemaker at x=0).
"""
from pathlib import Path

from viva_cpm.viz import capture_frames, cpm_flipbook
from viva_cpm_studies.dicty import scenes

OUT = Path("workspace/foundation_movie/streaming.html")
N_STEPS = scenes.MCS      # 3000
STRIDE = 120              # ~25 frames

w, ef, wc, ids = scenes.build_streaming_scene(gated=True, pace=True, seed=1)
print(f"scene: {scenes.NX}x{scenes.NY}, {len(ids)} responsive cells, "
      f"pacemaker x=0 period={scenes.PERIOD}, driving {N_STEPS} MCS...")

frames = capture_frames(
    w, N_STEPS, stride=STRIDE,
    step_fn=lambda world: wc.step(),
    field_fn=lambda world: world.field_conc(ef.field_idx),   # cAMP activator (the waves)
)
print(f"captured {len(frames)} frames (with cAMP field)")

fb = cpm_flipbook(
    frames,
    type_names={1: "responsive", 2: "refractory"},
    grid_resolution_um=5.0,                      # Maree/dicty: 1 grid pt = 5 um
    title="Dictyostelium cAMP waves + gated chemotactic streaming (foundation)",
    time_label=lambda f: f"MCS {f['step']}",
    slider_prefix="",
    field_cmap="magma",
    field_label="cAMP (model units)",
    max_frames=28,
)
print(f"flipbook: {len(fb)} frames after decimation")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(fb.to_html())
print(f"wrote {OUT.resolve()}  ({len(fb.to_html().encode())//1024} KiB)")
