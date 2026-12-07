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
# Non-excitable extracellular medium (self-organized mode): a large `a` puts the
# firing threshold c1 = a/(C1+C2) above any wave amplitude, so medium sites never
# fire -- they only diffuse (engine) and leak cAMP (f = C1*c decay branch). Cells
# are the active elements; the medium just conducts between them.
A_MEDIUM_NONEXCITABLE = 30.0


def diffusion_constant(params: CampParams) -> float:
    """Engine diffusion constant that reproduces the oracle's D/dx^2."""
    return params.D / params.dx**2


class ExcitableField:
    @classmethod
    def create(cls, world, name, params: CampParams, dt: float | None = None,
               a: float | None = None, self_organized: bool = False,
               type_a: dict | None = None, a_medium: float | None = None):
        """Create the engine field with decay=0 and d=D_c/dx^2 and wire it up.
        Call before `world.finalize`.

        ``self_organized=True`` drives the medium from the CELLS (per-site reaction
        parameter ``a`` keyed by cell type: see ``__init__``) instead of an external
        ``pacemaker``; the caller then does NOT register a pacemaker. Default False
        keeps the fixed-clock pacemaker behaviour (study #1 substrate unchanged)."""
        dt = params.dt if dt is None else dt
        idx = world.add_field(name, diffusion_constant(params), 0.0)
        world.set_field_dynamics(idx, dt, 1)
        return cls(world, idx, params, dt, a=a, self_organized=self_organized,
                   type_a=type_a, a_medium=a_medium)

    def __init__(self, world, field_idx, params: CampParams, dt: float,
                 a: float | None = None, self_organized: bool = False,
                 type_a: dict | None = None, a_medium: float | None = None):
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
        # SELF-ORGANIZED mode: the reaction parameter `a` is a PER-SITE array keyed
        # by the owning cell's type (recomputed each step as cells move), so the
        # medium is driven by the cells, not an external clock:
        #   `type_a` = {cell_type: a}, e.g. autocycling -> a_osc (a<0, autonomous
        #   oscillator = wave nuclei), responsive cells -> a_relay (a>0, excitable
        #   relay). Any site not in `type_a` (incl. medium, owner 0) gets `a_medium`
        #   (non-excitable). When off (default), `a` is the scalar used by the
        #   pacemaker-driven study-#1 substrate.
        self.self_organized = bool(self_organized)
        self.type_a = dict(type_a) if type_a else {}
        self.a_medium = (A_MEDIUM_NONEXCITABLE if a_medium is None else float(a_medium))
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

    def site_a(self):
        """Per-site reaction parameter `a` (length nx*ny*nz) from the CURRENT cell
        ownership: each lattice site takes the `a` of its owner cell's type
        (``type_a``), else `a_medium` (medium owner 0 and any unlisted type). Called
        every step in self-organized mode so `a` tracks the moving cells."""
        owner = np.asarray(self.world.snapshot())
        types = np.asarray(self.world.cell_types())
        site_type = types[owner]                       # owner 0 -> types[0] = 0 (medium)
        a = np.full(owner.shape, self.a_medium, dtype=float)
        for t, av in self.type_a.items():
            a[site_type == int(t)] = float(av)
        return a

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

    def step(self, advance: bool = True) -> None:
        """Advance the field one MCS (diffusion + local reaction).

        ``advance`` controls the diffusion half-step. ``world.step(1)`` ALSO diffuses
        every field once (it calls ``advance_fields`` internally), so a moving-cell
        loop that interleaves ``ef.step()`` with ``world.step(1)`` diffuses the field
        TWICE per MCS while reacting once. For a pacemaker that force-injects a
        suprathreshold source each period this only rescales wave speed and is
        harmless (and the study-#1 substrate was calibrated with it), but a SELF-
        ORGANIZED oscillator, which must self-excite from rest, is bled below its
        firing threshold by the doubled diffusive loss and never fires. In that
        interleaved case call ``step(advance=False)`` so the field diffuses exactly
        once per MCS (``world.step`` owns the diffusion, this call owns the reaction).
        A field-only loop (frozen cells, no ``world.step``) keeps the default
        ``advance=True`` and owns its own single diffusion."""
        for site, period, radius, level in self._pacemakers:
            if self.t % period == 0:
                self.stimulate_site(site, radius, level)
        nx, ny, nz = self.dims
        w, idx = self.world, self.field_idx
        if advance:
            w.advance_fields(1)
        c = np.asarray(w.field_conc(idx), dtype=float)
        # base reaction parameter: per-site (keyed by cell type) when self-organized,
        # else the scalar pacemaker-mode value.
        a_base = self.site_a() if self.self_organized else self.a
        if self.light_a is None:
            a_eff = a_base
        else:
            base = self.params.a_relay if a_base is None else a_base
            # light raises excitability by LOWERING a toward a_osc (the floor);
            # composes with a per-site a_base by element-wise subtraction.
            a_eff = np.maximum(base - self.light_a, self.params.a_osc)
        c2, self.v = excite_step(c, self.v, params=self.params, a=a_eff, dt=self.dt)
        dc = c2 - c
        for s in np.nonzero(np.abs(dc) > WRITE_EPS)[0]:
            x = int(s % nx); y = int((s // nx) % ny); z = int(s // (nx * ny))
            w.field_add_source_at(idx, x, y, z, float(dc[s]))
        self.t += 1
