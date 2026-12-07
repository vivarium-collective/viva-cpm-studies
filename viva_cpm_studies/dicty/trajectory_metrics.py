"""Slug / aggregate kinematics metrics (pure numpy, no engine coupling).

Inputs are what the CPM engine emits: per-frame ``cell_coms()`` lists of
(x, y, z) and flat ``snapshot()`` label arrays (index = x + y*nx + z*nx*ny,
0 = medium) with ``dims = (nx, ny, nz)``.

Conventions
-----------
* Lengths are in lattice units; ``dt`` is time per frame.
* Angles are DEGREES. Headings/orientation are measured in the x-y plane,
  counter-clockwise from +x.
* Every degenerate input (empty mask, one frame, zero-length path, dt<=0,
  singular inertia tensor) returns 0.0, never NaN or an exception.
"""
from __future__ import annotations

import math

import numpy as np


def aggregate_centroid(coms) -> tuple[float, float, float]:
    """Mean of one frame's cell centres of mass; (0,0,0) if there are none."""
    a = np.asarray(coms, dtype=float).reshape(-1, 3)
    if a.shape[0] == 0:
        return (0.0, 0.0, 0.0)
    m = a.mean(axis=0)
    return (float(m[0]), float(m[1]), float(m[2]))


def migration_speed(centroids, dt: float) -> float:
    """Total path length / total elapsed time (3D), elapsed = (n-1)*dt."""
    a = np.asarray(centroids, dtype=float).reshape(-1, 3)
    if a.shape[0] < 2 or not dt > 0:
        return 0.0
    path = float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())
    return path / ((a.shape[0] - 1) * dt)


def turning_angle(centroids) -> float:
    """Net heading change (degrees) from the first to the last non-zero step.

    Heading is the x-y direction of a step. Sign: positive = counter-clockwise
    (left turn), result wrapped to (-180, 180]. Zero-length steps are ignored;
    fewer than two headings gives 0.0.
    """
    a = np.asarray(centroids, dtype=float).reshape(-1, 3)
    if a.shape[0] < 3:
        return 0.0
    d = np.diff(a, axis=0)[:, :2]
    d = d[np.linalg.norm(d, axis=1) > 1e-12]
    if d.shape[0] < 2:
        return 0.0
    h0 = math.atan2(d[0, 1], d[0, 0])
    h1 = math.atan2(d[-1, 1], d[-1, 0])
    deg = math.degrees(h1 - h0)
    deg = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if deg == -180.0 else float(deg)


def elongation_rate(elongations, dt: float) -> float:
    """(last - first) elongation per unit time; 0.0 for <2 frames or dt<=0."""
    e = list(elongations)
    if len(e) < 2 or not dt > 0:
        return 0.0
    return float(e[-1] - e[0]) / ((len(e) - 1) * dt)


def _axes(labels, dims, mask):
    """(angle_deg, major/minor ratio) from the x-y pixel covariance of the mask.

    ``mask`` is a cell id (int) or a boolean array over the flat labels.
    Sites are projected onto the x-y plane (z collapsed). Returns (0.0, 0.0)
    if the region has <2 sites or a degenerate (zero minor-axis) tensor.
    """
    nx, ny, nz = dims
    lab = np.asarray(labels).reshape(nz, ny, nx)
    if isinstance(mask, (int, np.integer)):
        sel = lab == mask
    else:
        sel = np.asarray(mask, dtype=bool).reshape(nz, ny, nx)
    zs, ys, xs = np.nonzero(sel)
    if xs.size < 2:
        return 0.0, 0.0
    pts = np.stack([xs, ys]).astype(float)
    cov = np.cov(pts, bias=True)
    w, v = np.linalg.eigh(cov)  # ascending
    if not np.all(np.isfinite(w)) or w[1] <= 1e-12:
        return 0.0, 0.0
    angle = math.degrees(math.atan2(v[1, 1], v[0, 1])) % 180.0
    if w[0] <= 1e-12:
        return float(angle), 0.0
    return float(angle), float(math.sqrt(w[1] / w[0]))


def orientation(labels, dims, mask) -> float:
    """Principal (major) axis angle in degrees, in [0, 180), x-y plane.

    WARNING: the result is an UNDIRECTED axial angle in [0, 180). Near the seam
    (~0 vs ~180) a tiny real rotation looks like ~180 deg. Consumers MUST
    difference orientations with `axial_angle_diff`, never by plain subtraction.
    """
    return _axes(labels, dims, mask)[0]


def axial_angle_diff(a: float, b: float) -> float:
    """Signed smallest difference b - a between two axial (mod-180) angles,
    in degrees, in [-90, 90)."""
    return ((b - a + 90.0) % 180.0) - 90.0


def elongation(labels, dims, mask) -> float:
    """Major/minor axis ratio (>= 1) = sqrt(lambda_max / lambda_min) of the
    x-y second-moment tensor; 0.0 if degenerate (empty, single site, line)."""
    return _axes(labels, dims, mask)[1]
