"""cAMP excitable kinetics oracle (0D / 1D) for Dictyostelium CPM studies.

Panfilov-Pertsov piecewise-linear ("Pushchino") excitable medium used by
Maree & Hogeweg; parameters and bands live in
workspace/references/dicty_bands.yaml (not hardcoded here)::

    dc/dt = D*lap(c) - f(c) - r
    dr/dt = eps(c)*(k*c - r)
    f(c)  = C1*c (c<c1); -C2*c + a (c1<=c<=c2); C3*(c-1) (c>c2)
    c1 = a/(C1+C2);  c2 = (a+C3)/(C2+C3)

`excite_step` is the LOCAL reaction only (explicit Euler); diffusion is a
separate concern (the CPM engine later, `simulate_1d` here for the oracle).
Unit conversion (bands `scaling`): 1 step = 0.1 s, 1 grid point = 5 um, so
speed[um/min] = grid_per_step * 5 * 60/0.1 and time[min] = steps*0.1/60.
Superseded reference: workspace/references/derivations/camp_wave_derivation.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_BANDS = "workspace/references/dicty_bands.yaml"


def _find_default() -> Path:
    p = Path(DEFAULT_BANDS)
    if p.exists():
        return p
    return Path(__file__).resolve().parents[2] / DEFAULT_BANDS


@dataclass(frozen=True)
class CampParams:
    C1: float; C2: float; C3: float
    eps1: float; eps2: float; eps3: float
    k: float
    D: float
    dt: float          # dimensionless PDE time step
    dx: float          # dimensionless PDE space step
    a_relay: float     # a > 0: excitable relay medium
    a_osc: float       # a < 0: autonomous oscillator
    r_th: float        # refractory gate (r > r_th)
    wave_speed: float          # um/min (published target)
    wave_period_min: float     # min (published range)
    wave_period_max: float
    refractory_period: float   # min (derived)
    s_per_step: float          # seconds per step
    um_per_grid: float         # micrometres per grid point
    wave_speed_rel: float
    refractory_rel: float
    wave_period_rel: float
    c_th: float = 0.05              # chemotaxis gate: c above threshold
    chemotaxis_strength: float = 200.0  # published mu (Maree); not a viva-cpm lambda

    @classmethod
    def from_bands_yaml(cls, path=DEFAULT_BANDS) -> "CampParams":
        p = Path(path)
        if not p.exists():
            if str(path) != DEFAULT_BANDS:
                raise FileNotFoundError(f"bands yaml not found: {path}")
            p = _find_default()  # default path, cwd-independent
        y = yaml.safe_load(p.read_text())
        kp = y["kinetics"]["params"]
        v = lambda n: float(kp[n]["value"])
        sc = y["scaling"]
        tol = y["tolerances"]
        s_per_step = float(re.search(r"=\s*([\d.]+)\s*s\b", sc["mcs_to_time"]).group(1))
        um_per_grid = float(re.search(r"=\s*([\d.]+)\s*um", sc["lattice_to_space"]).group(1))
        # loud guard against a regex mis-parse (sane physical ranges)
        if not (0.01 <= s_per_step <= 10) or not (0.1 <= um_per_grid <= 100):
            raise ValueError(f"implausible scaling parsed: {s_per_step} s/step, "
                             f"{um_per_grid} um/grid")
        return cls(
            C1=v("C1"), C2=v("C2"), C3=v("C3"),
            eps1=v("eps1"), eps2=v("eps2"), eps3=v("eps3"), k=v("k"),
            D=float(y["camp_diffusion_D"]["value"]),
            dt=v("dt_pde"), dx=v("dx_pde"),
            a_relay=v("a_excitable_relay"), a_osc=v("a_oscillatory"),
            r_th=v("r_th"),
            wave_speed=float(y["wave_speed"]["value"]),
            wave_period_min=float(y["wave_period"]["value_min"]),
            wave_period_max=float(y["wave_period"]["value_max"]),
            refractory_period=float(y["refractory_period"]["value"]),
            s_per_step=s_per_step, um_per_grid=um_per_grid,
            wave_speed_rel=float(tol["wave_speed_rel"]["value"]),
            refractory_rel=float(tol["refractory_rel"]["value"]),
            wave_period_rel=float(tol["wave_period_rel"]["value"]),
            c_th=v("c_th"),
            chemotaxis_strength=float(y["chemotaxis_strength"]["value"]),
        )


def excite_step(c, r, *, params: CampParams, a: float | None = None,
                dt: float | None = None):
    """One explicit-Euler LOCAL reaction step (no diffusion). Vectorised.

    `a` defaults to the relay (excitable) value.
    """
    P = params
    a = P.a_relay if a is None else a
    dt = P.dt if dt is None else dt
    c = np.asarray(c, dtype=float)
    r = np.asarray(r, dtype=float)
    c1 = a / (P.C1 + P.C2)
    c2 = (a + P.C3) / (P.C2 + P.C3)
    lo, hi = c < c1, c > c2
    f = np.where(lo, P.C1 * c, np.where(hi, P.C3 * (c - 1), -P.C2 * c + a))
    eps = np.where(lo, P.eps1, np.where(hi, P.eps3, P.eps2))
    return c + dt * (-f - r), r + dt * eps * (P.k * c - r)


def simulate_0d(stimulus, *, params: CampParams, a=None, dt=None, steps,
                return_r=False):
    """Single well-mixed point, initial c = stimulus, r = 0. Returns c(t)
    (length steps+1, including the initial state), or r(t) if return_r."""
    c = np.array([float(stimulus)]); r = np.zeros(1)
    out = np.empty(steps + 1)
    out[0] = r[0] if return_r else c[0]
    for i in range(steps):
        c, r = excite_step(c, r, params=params, a=a, dt=dt)
        out[i + 1] = r[0] if return_r else c[0]
    return out


def _laplacian(c, dx):
    p = np.pad(c, 1, mode="edge")  # zero-flux (Neumann) boundaries
    return (p[2:] - 2 * p[1:-1] + p[:-2]) / dx**2


def simulate_1d(init, *, params: CampParams, a=None, D=None, dx=None,
                dt=None, steps, stride=1, return_r=False):
    """1D reaction-diffusion (explicit central-difference Laplacian; oracle
    only). Returns frames of c, shape (steps//stride + 1, n); frame j is the
    state after j*stride steps. With return_r=True returns (c_frames, r_frames)."""
    D = params.D if D is None else D
    dx = params.dx if dx is None else dx
    dt = params.dt if dt is None else dt
    c = np.array(init, dtype=float); r = np.zeros_like(c)
    frames = [c.copy()]; rframes = [r.copy()]
    for i in range(1, steps + 1):
        lap = D * _laplacian(c, dx)
        c, r = excite_step(c, r, params=params, a=a, dt=dt)
        c = c + dt * lap  # diffusion from the pre-step state (operator split)
        if i % stride == 0:
            frames.append(c.copy()); rframes.append(r.copy())
    if return_r:
        return np.array(frames), np.array(rframes)
    return np.array(frames)
