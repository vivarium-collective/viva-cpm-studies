"""Excitable cAMP medium on the REAL viva-cpm lattice field (Light coupling).

Operator splitting per MCS (`ExcitableField.step`):
  1. `world.advance_fields(1)`: the Rust engine applies DIFFUSION only
     (field decay must be 0 so the reaction term owns all non-diffusive dynamics).
  2. read c = `world.field_conc(idx)` (whole lattice).
  3. LOCAL reaction `excite_step` (Task 2 kinetics, reused) returns a new c
     and the new refractory array, which is stored back into `self.v`.
  4. write only the changed sites' increment `dc` back with `field_add_source_at`.

Unit mapping (verified by tests): the engine diffuses with unit lattice spacing,
the oracle uses dx_pde = 0.37, so create the engine field with
    d_engine = D_c / dx_pde**2  (= 7.30)   decay = 0   engine dt = dt_pde (0.01)
and call `set_field_dynamics(idx, dt_pde, 1)`.
SUPPORTED PATH: `ExcitableField.create(world, name, params, dt)` builds the field
with exactly these settings (call it BEFORE `world.finalize`). The plain
constructor wraps an existing field and cannot inspect its decay/d (the engine
exposes no getter), so the caller must have used the mapping above.
Anisotropy: the 4/8-neighbour lattice Laplacian makes diagonal fronts slightly
faster than axis-aligned ones; speed is validated on a planar axis-aligned front.

Engine diffusion per MCS (dt*d = 0.073 per neighbour) equals the oracle's dt*D/dx^2. One lattice site is
one PDE site, so 1 grid pt = 5 um and 1 MCS = 0.1 s as in Task 2. Speed:
um/min = (grid pts / MCS) * 5 * 60/0.1. See `diffusion_constant(params)`.

`self.v` is indexed by SITE (x + y*nx + z*nx*ny), never by cell id.
World boundaries available in viva-cpm 0.1.3: "periodic" and "noflux".
"""
from __future__ import annotations

import numpy as np

from .camp_kinetics import CampParams, excite_step

WRITE_EPS = 1e-9


def diffusion_constant(params: CampParams) -> float:
    """Engine diffusion constant that reproduces the oracle's D/dx^2."""
    return params.D / params.dx**2


class ExcitableField:
    @classmethod
    def create(cls, world, name, params: CampParams, dt: float | None = None,
               a: float | None = None):
        """Create the engine field with decay=0 and d=D_c/dx^2 and wire it up.
        Call before `world.finalize`."""
        dt = params.dt if dt is None else dt
        idx = world.add_field(name, diffusion_constant(params), 0.0)
        world.set_field_dynamics(idx, dt, 1)
        return cls(world, idx, params, dt, a=a)

    def __init__(self, world, field_idx, params: CampParams, dt: float,
                 a: float | None = None):
        nx, ny, nz = world.dims()
        ndim = sum(1 for n in (nx, ny, nz) if n > 1) or 1
        d = diffusion_constant(params)
        if dt * d * 2 * ndim >= 1.0:
            raise ValueError(
                f"unstable explicit diffusion: dt*D*2*ndim = {dt*d*2*ndim:.3f} >= 1")
        self.world, self.field_idx, self.params = world, field_idx, params
        self.dt, self.a = dt, a
        self.dims = (nx, ny, nz)
        self.v = np.zeros(nx * ny * nz)
        self._pacemakers = []  # [site_index_list, period, amplitude]
        self.t = 0
        # Phototaxis coupling (OFF by default -> study #1 behaviour is unchanged).
        # When set, `light_a` is a non-negative site-indexed (x + y*nx + z*nx*ny)
        # EXCITABILITY GAIN from focused light. In this Panfilov parameterisation
        # the medium gets MORE excitable (lower firing threshold, faster wave) as
        # the parameter `a` is LOWERED toward the oscillatory value a_osc (verified:
        # a=+0.10 -> slow wave, a=-0.10 -> ~7x faster / autonomous). So light raises
        # excitability by SUBTRACTING its gain from `a`, clamped at a_osc so a lit
        # voxel is at most maximally excitable (never a runaway). a_osc is the floor.
        self.light_a = None

    def set_light_a(self, light_a) -> None:
        """Set the per-site non-negative excitability gain from focused light.

        ``light_a``: site-indexed array (length nx*ny*nz) SUBTRACTED from ``a`` in
        the reaction step (lower a = more excitable), or ``None`` to turn the
        coupling off. Clamped so a_eff >= a_osc. Zero gain leaves `a` unchanged, so
        absent light reproduces the unlit medium exactly."""
        if light_a is None:
            self.light_a = None
            return
        la = np.asarray(light_a, dtype=float)
        if la.shape != self.v.shape:
            raise ValueError(f"light_a shape {la.shape} != field {self.v.shape}")
        self.light_a = np.clip(la, 0.0, None)

    def site(self, x, y, z=0):
        nx, ny, _ = self.dims
        return x + y * nx + z * nx * ny

    def stimulate_site(self, site, radius=0, level=1.0):
        """Raise c up to `level` at sites within Euclidean `radius` of `site` (x,y,z); never lowers c."""
        nx, ny, nz = self.dims
        x0, y0, z0 = site
        c = np.asarray(self.world.field_conc(self.field_idx))
        r = int(np.ceil(radius))
        for z in range(max(0, z0 - r), min(nz, z0 + r + 1)):
            for y in range(max(0, y0 - r), min(ny, y0 + r + 1)):
                for x in range(max(0, x0 - r), min(nx, x0 + r + 1)):
                    if (x-x0)**2 + (y-y0)**2 + (z-z0)**2 <= radius**2 + 1e-9:
                        amt = level - c[self.site(x, y, z)]
                        if amt > 0:
                            self.world.field_add_source_at(self.field_idx, x, y, z, amt)

    def pacemaker(self, site, period, radius=0, level=1.0):
        """Periodic suprathreshold source: fires every `period` MCS."""
        self._pacemakers.append((tuple(site), int(period), radius, level))

    def step(self) -> None:
        for site, period, radius, level in self._pacemakers:
            if self.t % period == 0:
                self.stimulate_site(site, radius, level)
        nx, ny, nz = self.dims
        w, idx = self.world, self.field_idx
        w.advance_fields(1)
        c = np.asarray(w.field_conc(idx), dtype=float)
        if self.light_a is None:
            a_eff = self.a
        else:
            base = self.params.a_relay if self.a is None else self.a
            # light raises excitability by LOWERING a toward a_osc (the floor)
            a_eff = np.maximum(base - self.light_a, self.params.a_osc)
        c2, self.v = excite_step(c, self.v, params=self.params, a=a_eff, dt=self.dt)
        dc = c2 - c
        for s in np.nonzero(np.abs(dc) > WRITE_EPS)[0]:
            x = int(s % nx); y = int((s // nx) % ny); z = int(s // (nx * ny))
            w.field_add_source_at(idx, x, y, z, float(dc[s]))
        self.t += 1
