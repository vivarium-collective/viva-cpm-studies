"""Geometric-optics lens for slug phototaxis (Maree, Panfilov & Hogeweg 1999).

The paper's phototaxis mechanism is OPTICAL: the slug is a translucent refracting
body; a lateral light beam entering one side is refracted by the slug's curved
surface and FOCUSED onto the far (distal) edge, where the concentrated light
locally raises cAMP excitability. The scroll wave then speeds up on the lit
distal side and the slug turns toward the light.

This module is a MINIMAL, honest approximation of that optics (a feasibility
spike, not the paper's full Helmholtz solve). It traces parallel light rays
through the slug body treated as a graded-index medium and returns a per-voxel
focused-intensity field. The distal-edge focus is NOT imposed -- it EMERGES from
the slug geometry via ray convergence, so "the focus lands on the distal edge" is
a real result of the lens, not a tautology.

Method (paraxial eikonal ray tracing, per horizontal lattice slice):
  - Light enters as parallel rays travelling along +x (one ray per lattice row y),
    one independent 2D trace per z-slice.
  - Inside the body the refractive index is ``n_slug`` (> 1), outside it is 1. A
    smoothed index field n(x, y) is built from the occupied-cell mask.
  - Each ray obeys the paraxial ray equation  d2y/dx2 = d(ln n)/dy : at the body's
    curved boundary the transverse index gradient points inward, so rays bend
    toward the body axis and CONVERGE on the far side. Ray intensity is deposited
    along each path; the convergence makes a bright band -- the focus.
  - For a body longer along x than across y (a slug pointing at the light), the
    convergence falls near/just past the distal surface: the emergent distal peak.

The output is a non-negative intensity field (0 outside any illuminated region).
It is fed to ``ExcitableField.set_light_a`` as a local gain on the excitability
parameter ``a``. Default-off elsewhere: no light -> study #1 behaviour unchanged.
"""
from __future__ import annotations

import numpy as np

N_SLUG = 1.33          # slug refractive index relative to agar (water-like; paper treats the slug as a refracting translucent body)
SMOOTH = 1.0           # Gaussian sigma (voxels) smoothing the index field -> finite surface gradients for refraction
DEFAULT_DIR = (1.0, 0.0, 0.0)   # lateral beam direction (+x)


def occupied_mask(world) -> np.ndarray:
    """Boolean (nz, ny, nx) mask of voxels owned by any cell (the slug body)."""
    nx, ny, nz = world.dims()
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)
    return owner > 0


def _smooth2d(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a 2D array (no scipy dependency)."""
    if sigma <= 0:
        return a.astype(float)
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    out = a.astype(float)
    # convolve along axis 0 then axis 1 with edge padding
    for ax in (0, 1):
        out = np.apply_along_axis(
            lambda m: np.convolve(np.pad(m, r, mode="edge"), k, mode="valid"), ax, out)
    return out


def _trace_slice(mask2d: np.ndarray, n_slug: float, smooth: float) -> np.ndarray:
    """Focused-intensity (ny, nx) for one z-slice, rays travelling +x.

    Paraxial eikonal: march x, bend each ray by d(ln n)/dy, deposit intensity
    along the path. Returns ray-density that is ~uniform where there is no body
    and peaks where rays converge (the focus)."""
    ny, nx = mask2d.shape
    if not mask2d.any():
        return np.zeros((ny, nx), dtype=float)
    n = 1.0 + (n_slug - 1.0) * _smooth2d(mask2d.astype(float), smooth)
    logn = np.log(n)
    # transverse (y) gradient of ln n at each (y, x)
    dlogn_dy = np.gradient(logn, axis=0)

    y0 = np.arange(ny, dtype=float)      # one ray per row, entering at x=0
    y = y0.copy()
    p = np.zeros(ny)                     # transverse slope dy/dx
    out = np.zeros((ny, nx), dtype=float)
    cols = np.arange(nx)
    for x in range(nx):
        yi = np.clip(np.rint(y).astype(int), 0, ny - 1)
        # deposit this ray's unit intensity at its current voxel
        np.add.at(out, (yi, np.full(ny, x)), 1.0)
        # bend by the local transverse index gradient, then advance (dx = 1)
        p = p + dlogn_dy[yi, x]
        y = y + p
    # focus is the EXCESS ray density over the flat (unfocused) background of 1/row
    out = np.clip(out - 1.0, 0.0, None)
    # only light that lands on/in the body matters for cAMP coupling
    out *= mask2d
    return out


def focused_light(mask: np.ndarray, direction=DEFAULT_DIR, *, n_slug: float = N_SLUG,
                  smooth: float = SMOOTH, normalize: bool = True) -> np.ndarray:
    """Per-voxel focused light intensity (nz, ny, nx) for a lateral beam.

    ``mask``: (nz, ny, nx) occupied-cell mask (``occupied_mask``).
    ``direction``: lateral beam direction; axis-aligned +x or -x supported (the
        spike's lit condition uses +x). Non-x directions raise -- out of scope.
    Rays are traced per z-slice (``_trace_slice``). The result is the EMERGENT
    convergence pattern: zero where no body is illuminated, peaked where the
    slug's curvature focuses the beam (the distal edge for a slug pointing at the
    light). With ``normalize`` the peak is scaled to 1 so the caller's coupling
    strength has a stable meaning."""
    d = np.asarray(direction, float)
    if not (abs(d[0]) > 0 and d[1] == 0 and (len(d) < 3 or d[2] == 0)):
        raise ValueError("only axis-aligned +x/-x beams are supported in this spike")
    flip = d[0] < 0
    nz, ny, nx = mask.shape
    out = np.zeros((nz, ny, nx), dtype=float)
    for z in range(nz):
        m = mask[z]
        if flip:
            m = m[:, ::-1]
        f = _trace_slice(m, n_slug, smooth)
        if flip:
            f = f[:, ::-1]
        out[z] = f
    if normalize:
        pos = out[out > 0]
        if pos.size:
            # normalise by a high percentile (not the single peak voxel) and clip,
            # so the focal BAND -- not one delta spike -- gets ~unit gain. A real
            # optical focus has finite width/depth; a near-delta gain over one voxel
            # cannot perturb a travelling wave. Declared modeling choice.
            scale = np.quantile(pos, 0.95)
            if scale > 0:
                out = np.clip(out / scale, 0.0, 1.0)
    return out
