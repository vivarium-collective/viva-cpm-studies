"""Dictyostelium foundations: excitable cAMP medium, wavefront chemotaxis, metrics.

Foundation boundaries / caveats (read before building a study on this layer)
----------------------------------------------------------------------------
* Excitable kinetics are applied UNIFORMLY to every lattice site. Non-signalling
  region kinetics (Maree 2002 Eq. 6: decay toward c0=-0.3 for stalk / pathfinder
  / slime-sheath types) are NOT modeled; `c0` / `d_c` are recorded in
  `dicty_bands.yaml` but not yet consumed. Studies #3/#4 (culmination) must add
  spatially heterogeneous signalling vs non-signalling kinetics.
* `orientation` / `elongation` use the x-y projection only (z ignored) -- this
  matters for the 3D slug of study #1. `orientation` is an undirected axial
  angle in [0, 180): difference it with `axial_angle_diff`, never by subtraction.
* `lambda_chemo` is tuned for observable streaming, NOT calibrated to the
  paper's mu=200 (different H-scaling). Streaming-velocity figure-matching is
  study #1's job.
* The shared streaming scene and sign convention live in `scenes.py`
  (`net_displacement_toward_pacemaker`: positive = toward the pacemaker).
"""
from .camp_kinetics import CampParams
from .excitable_field import ExcitableField
from .trajectory_metrics import (
    aggregate_centroid, axial_angle_diff, elongation, elongation_rate, migration_speed,
    orientation, turning_angle)
from .wavefront_chemotaxis import WavefrontChemotaxis

__all__ = [
    "CampParams", "ExcitableField", "WavefrontChemotaxis",
    "aggregate_centroid", "axial_angle_diff", "migration_speed", "orientation", "elongation",
    "turning_angle", "elongation_rate",
]
