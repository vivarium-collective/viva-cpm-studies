"""Reduced-scale 3D Dictyostelium aggregation scene (Savill & Hogeweg 1997 SPIKE).

3D analogue of ``scenes.build_streaming_scene``: a monolayer of chemotactic
prestalk/prespore amoebae on the ground (z=0 wall of a "noflux" lattice) with a
small autocycling cluster at the lattice-centre column that drives excitable
cAMP waves through the REUSED foundation (``ExcitableField`` pacemaker +
``WavefrontChemotaxis`` c>c_th and v<r_th gate). Native viva-cpm; no engine change.

REDUCTION (documented modeling decision; paper values in brackets)
  lattice 48x48x28 [150x150x100] (CONTRACT scale; the SPIKE used z=12 and the
  mound hit the ceiling); 64 cells = 4 autocycling + 12 prestalk + 48 prespore
  [832; 4 / 20% / 80%] so prestalk:prespore = 12:48 = 1:4 as in the paper;
  target volume 48 voxels (4x4x3 block) [68]; ground coverage 64*16/2304 =
  seed-footprint ground coverage 64*16/2304 = 44% [59%] (inside the 40-55% band; cells
  relax to ~39 voxels). The faithful-SHAPE part: a sparse
  non-confluent monolayer (so cells must migrate to meet), 1:4 prestalk:prespore
  ratio, centre pacemaker cluster, wave period >> wave transit time across the
  box. Box is ~1/3 linear scale, so streams are short and mounds small.

TYPE CODES (CPM types; chemotaxis toggles resp<->refr each MCS, so each kind
needs a responsive and a refractory twin that share contact energies)
  0 medium
  1 autocycling (a): no chemotaxis, pacemaker site, adhesion as prestalk
  2 prestalk responsive (k)     4 prestalk refractory (k, gate off)
  3 prespore responsive (p)     5 prespore refractory (p, gate off)

MODELING DECISIONS (provenance: theory / us, NOT paper-stated numbers; the
Fig 1 caption J list is ambiguous in the PDF, Open decision #1)
  Principle (paper Sec 2): homotypic adhesion stronger than heterotypic, cell-
  medium J high so cells cohere; sorting by differential adhesion.
  J(k,k)=J(a,a)=J(a,k)=2; J(p,p)=3; J(k,p)=J(a,p)=6 (lower J = stronger
  adhesion). Twins share their kind's row.
  DIFFERENTIAL CELL-MEDIUM ADHESION (slug-stage MODIFY; provenance: theory,
  paper leaves exact J ambiguous -- Open decision #1 -- but states the principle
  gamma = J_{t1,M}+J_{t2,M}-J_{t1,t2} and that prestalk end up at the slug
  front, by differential adhesion ONLY, Sec 5). The single J(cell,M)=8 of the
  contract build gave both types the same surface-tension asymmetry (none) and
  sorting ran backwards. Now J(k,M) = J_PRESTALK_MEDIUM and J(p,M) =
  J_PRESPORE_MEDIUM with surface tension gamma_{t,M} = J_{t,M} - 0.5*J_{t,t}
  (see ``surface_tensions``); the chosen values give gamma_{k,M} < gamma_{p,M}
  (prestalk = the lower-tension, wetting-the-medium type -> surface/front) while
  homotypic < heterotypic is kept. The autocycling cells are adhesion-wise
  prestalk (kind k). Values + sweep: see the slug report; not paper numbers.
  lambda_V=5.0; surface constraint OFF (lambda_S=0: the engine's surface
  measure is not voxel-face area, 452 for a 4x4x3 block, so an S target would be
  arbitrary). Paper states none of these.
  Temperature 4.0 (viva-cpm scale, as in scenes.py). lambda_chemo = foundation
  DEFAULT (500). Pacemaker period 600 MCS (foundation scene uses 1200 in 2D;
  shorter here because the box is small). Gravity: ``set_gravity`` applies a
  per-type external force (-y, -z) toggled on after ``gravity_onset`` MCS (paper:
  after 25 waves ~ 177 min; the 1/3-scale box forms its mound in ~5 waves, so the
  onset is a declared parameter chosen after the centre occupancy plateaus, see
  savill_run.GRAVITY_ONSET). After the onset the pacemaker follows the
  autocycling cells (they ARE the cAMP source in the paper; the fixed ground
  site would leave the crawling slug behind) -- ``_Chemotaxis.follow_autocycling``.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from viva_cpm.cpm_core import World

from .camp_kinetics import CampParams
from .excitable_field import ExcitableField
from .wavefront_chemotaxis import DEFAULT_LAMBDA_CHEMO, WavefrontChemotaxis

LATTICE = (48, 48, 28)
TEMP = 4.0
PERIOD = 600
MEDIUM, AUTO, PRESTALK, PRESPORE, PRESTALK_REFR, PRESPORE_REFR = 0, 1, 2, 3, 4, 5
TYPE_NAMES = {MEDIUM: "medium", AUTO: "autocycling", PRESTALK: "prestalk",
              PRESPORE: "prespore", PRESTALK_REFR: "prestalk (gate off)",
              PRESPORE_REFR: "prespore (gate off)"}
J_PRESTALK, J_PRESPORE, J_HETERO = 2.0, 3.0, 6.0
J_PRESTALK_MEDIUM, J_PRESPORE_MEDIUM = 6.0, 9.0   # theory-grounded; see docstring
J_CELL_MEDIUM = J_PRESPORE_MEDIUM                 # back-compat alias (old single value was 8)
V_TARGET, LAMBDA_V, S_TARGET, LAMBDA_S = 48.0, 5.0, 0.0, 0.0
PITCH, ORIGIN, BLOCK = 5, 2, (4, 4, 3)

# ---- Signal-gated motility (M1; opt-in via signal_gated, OFF by default) --------
# QUIESCENT is a shared, motility-suppressed cell type a cell is switched INTO when it
# is off the cAMP wavefront (see quiesce_off_wavefront / _Chemotaxis._gate_motility).
# Its very stiff contacts to medium + every other type make the boundary near-frozen
# at T=4 (copy attempts cost >> T, so they are rejected), and connectivity-on blocks
# fragmentation -- so an off-wavefront cell holds shape/position between waves. Unused
# (never switched into) unless signal_gated=True, so the default path is untouched.
QUIESCENT = 11
QUIESCENT_J = 40.0            # stiff contact energy (Task-3 calibration knob)
_N_TYPES_FOR_QUIESCENT = 12   # types 0..11 (aggregation 0-5, culmination 6-10, QUIESCENT 11)


def install_quiescent_type(world, ef, *, j=QUIESCENT_J, n_types=_N_TYPES_FOR_QUIESCENT):
    """Wire the shared QUIESCENT motility-suppressed type: chemotaxis off, very stiff
    contacts to medium and every other type (near-frozen boundary), connectivity on.

    MUST be called BEFORE ``world.finalize``: the engine locks all contact energies at
    finalize (post-finalize ``set_contact`` is a verified no-op), and the stiff contacts
    ARE the freeze lever. ``build_aggregation_scene(signal_gated=True)`` calls this at
    the right point; callers that build their own world must do likewise pre-finalize."""
    world.set_chemotaxis(ef.field_idx, QUIESCENT, 0.0)
    for t in range(n_types):
        world.set_contact(min(t, QUIESCENT), max(t, QUIESCENT), float(j))
    world.set_connectivity(QUIESCENT, True)


def quiesce_off_wavefront(world, wcs, quiescent_type=QUIESCENT):
    """Signal-gated motility, one MCS. Each ``WavefrontChemotaxis`` has JUST set every
    cell it tracks to ``responsive_type`` (on the wavefront, c>c_th and v<r_th) or
    ``refractory_type`` (off it) -- a decision read ONLY from the local cAMP state.
    Switch the off-wavefront (refractory) cells to the stiff QUIESCENT type so their
    motility is suppressed this step; leave on-wavefront (responsive) cells at normal
    motility + chemotaxis.

    The rule is identical for every cell in both arms and branches on nothing but the
    gate result: in the no-oscillation arm the field never crosses c_th, so every cell
    is always off-wavefront -> always quiescent -> static tissue, by the mechanism, not
    by any special case. Tracked cells keep EXPLICIT cell_ids, so a quiesced cell is
    re-evaluated (and re-activated) by the next ``wc.gate()`` regardless of its type."""
    refr = {wc.refractory_type for wc in wcs}
    types = list(world.cell_types())
    for wc in wcs:
        for cid in wc._chemotactic_ids():
            if types[cid] in refr:
                world.set_cell_type(cid, quiescent_type)

_KIND = {AUTO: "k", PRESTALK: "k", PRESTALK_REFR: "k",
         PRESPORE: "p", PRESPORE_REFR: "p"}


def surface_tensions(j_km=None, j_pm=None):
    """gamma_{t,M} = J_{t,M} - 0.5*J_{t,t} for prestalk (k) and prespore (p)."""
    j_km = J_PRESTALK_MEDIUM if j_km is None else j_km
    j_pm = J_PRESPORE_MEDIUM if j_pm is None else j_pm
    return {"k": j_km - 0.5 * J_PRESTALK, "p": j_pm - 0.5 * J_PRESPORE}


def _J(a, b, j_km=None, j_pm=None):
    if a == MEDIUM or b == MEDIUM:
        other = b if a == MEDIUM else a
        if other == MEDIUM:
            return 0.0
        if _KIND[other] == "k":
            return J_PRESTALK_MEDIUM if j_km is None else j_km
        return J_PRESPORE_MEDIUM if j_pm is None else j_pm
    ka, kb = _KIND[a], _KIND[b]
    if ka != kb:
        return J_HETERO
    return J_PRESTALK if ka == "k" else J_PRESPORE


def set_gravity(world, on: bool, strength: float = 1.0, lateral: bool = True,
                lateral_dir=(0.0, -1.0)) -> None:
    """Slug-onset bias: ground-holding -z force + a lateral topple push; off = 0.

    The lateral topple is along ``lateral_dir`` (unit xy; default (0,-1) = -y, the
    original behaviour) with magnitude ``strength``; -z (ground-holding) always has
    magnitude ``strength``. ``lateral=False`` keeps only -z (the 45-degree topple
    bias without the persistent sideways push, which in the reduced 48-wide box
    would otherwise drive the aggregate into a wall; see savill_run.LATERAL_MCS).

    PHOTOTAXIS use: setting ``lateral_dir`` along the light beam orients the slug's
    long axis ALONG the beam, which the optical lens needs to focus on a distal
    EDGE (a slug broadside to the beam has no distal edge to focus onto)."""
    s = float(strength) if on else 0.0
    lx, ly = (float(lateral_dir[0]), float(lateral_dir[1])) if lateral else (0.0, 0.0)
    for t in (AUTO, PRESTALK, PRESPORE, PRESTALK_REFR, PRESPORE_REFR):
        world.set_external_potential(t, s * lx, s * ly, -s)


def _placements(lattice, seed, n_prestalk, n_prespore, n_autocycling):
    """Deterministic cell layout: list of ((slot_i, slot_j), type) + centre slot.

    Shared by build_aggregation_scene (the runner) and the composite factory so
    the composite substrate and the runner seed the identical cells.
    """
    nx, ny, _ = lattice
    ns = (nx - ORIGIN - BLOCK[0]) // PITCH + 1
    ms = (ny - ORIGIN - BLOCK[1]) // PITCH + 1
    ci, cj = ns // 2, ms // 2
    # autocycling cluster: centre slot then its 4-neighbours (plus shape)
    near = [(ci, cj), (ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)]
    auto_slots = near[:n_autocycling]
    rng = np.random.default_rng(seed)
    free = [(i, j) for i in range(ns) for j in range(ms) if (i, j) not in near]
    rng.shuffle(free)
    n_other = n_prestalk + n_prespore
    if n_other > len(free) - 0:
        raise ValueError("too many cells for lattice")
    kinds = [PRESTALK] * n_prestalk + [PRESPORE] * n_prespore
    rng.shuffle(kinds)
    placements = [(s, AUTO) for s in auto_slots] + list(zip(free[:n_other], kinds))
    return placements, (ci, cj)


# Self-organized mode: the reaction parameter `a` is keyed by cell type so the
# WAVES SELF-ORGANIZE from the autocycling nuclei instead of an external clock.
# Autocycling -> a_osc (autonomous oscillator); every responsive cell (prestalk/
# prespore + refractory twins) -> a_relay (excitable relay); medium (and anything
# unlisted) -> non-excitable (ExcitableField.a_medium). Opt-in; default OFF so the
# pacemaker-driven study-#1 substrate is unchanged until a deliberate re-grade.
def self_organized_type_a(params):
    return {AUTO: params.a_osc,
            PRESTALK: params.a_relay, PRESTALK_REFR: params.a_relay,
            PRESPORE: params.a_relay, PRESPORE_REFR: params.a_relay}


# Stage-2 self-organized defaults: the autocycling nucleus must be a SOLID slab of
# at least ~8 voxels across to re-excite against the engine's 3-D diffusive loss
# (~0.44/MCS leaving each site); a single small cell / a plus-of-small-cells with
# gaps fires once and quenches. With a solid slab the oscillator sustains a periodic
# train, but the 3-D emergent period is diffusion-recharge-dominated (~6500 MCS,
# ~4.7x the 0-D ~1353 MCS) and is INSENSITIVE to nucleus size. Scaling the recovery
# rate eps (`eps_scale`) shortens that period into a usable range while keeping full
# amplitude + propagation (eps x4 -> ~2019 MCS, ~8 waves/15k; x6 -> ~1524 MCS). eps
# is scaled ONLY on the self-organized field; the chemotaxis gate (c_th, r_th) and
# a_osc/a_relay are unchanged, and D is NOT touched (wave speed stays faithful).
NUCLEUS_SIZE = 12          # solid AUTO slab footprint (voxels); >=8 sustains
EPS_SCALE = 4.0            # recovery-rate multiplier -> period ~2019 MCS


def build_aggregation_scene(*, lattice=LATTICE, seed=1, params=None,
                            n_prestalk=12, n_prespore=48, n_autocycling=4,
                            period=PERIOD, gated=True, pace=True,
                            j_km=None, j_pm=None, follow_after=None,
                            self_organized=False, a_medium=None,
                            nucleus_size=NUCLEUS_SIZE, eps_scale=EPS_SCALE,
                            signal_gated=False, quiescent_j=QUIESCENT_J,
                            pre_finalize_hook=None):
    """Return (world, excitable_field, wavefront_chemotaxis, cell_ids_by_type).

    ``self_organized=True`` drives the cAMP medium from the cells (per-site `a` by
    type) and registers NO external pacemaker; ``pace`` is then ignored for wave
    driving. The autocycling lineage is seeded as ONE solid ``nucleus_size``-wide
    AUTO slab (a sustaining oscillator nucleus; the small scattered AUTO cells are
    skipped), and the field's recovery rate eps is scaled by ``eps_scale`` to bring
    the emergent period into a usable range. Default False keeps the fixed-period
    pacemaker (study #1 behaviour) with the eps/nucleus knobs inert.

    ``signal_gated=True`` (opt-in; default OFF) makes per-cell MOTILITY depend on the
    local cAMP wave via the ``_Chemotaxis`` step listener (see ``_Chemotaxis`` and the
    signal-gated-motility design). It is a strict NO-OP when False, so the default /
    pacemaker / study-#1 path stays byte-identical. The gating mechanism itself is
    added in a later task; here the flag only threads through to the seam."""
    nx, ny, nz = lattice
    params = params or CampParams.from_bands_yaml()
    # eps-scaled copy for the self-organized field only (a_osc/a_relay/gates kept)
    params_field = params
    if self_organized and eps_scale != 1.0:
        params_field = dataclasses.replace(
            params, eps1=params.eps1 * eps_scale, eps2=params.eps2 * eps_scale,
            eps3=params.eps3 * eps_scale)
    w = World((nx, ny, nz), "noflux", 6, TEMP)
    type_a = self_organized_type_a(params_field) if self_organized else None
    # FINDING (validation): a strictly NON-EXCITABLE (absorbing) medium kills the
    # waves -- the engine's diffusion (~0.44/MCS leaving each site) bleeds the
    # autocycling oscillator's output into the absorbing medium before it can spike,
    # so no wave forms (c amplitude ~0.04, no propagation). The waves self-organize
    # and propagate to the lattice edge only when the medium stays CONDUCTIVE, i.e.
    # a_medium = a_relay (exactly the excitable medium study #1 used). So the only
    # faithful change here is the DRIVING (external clock -> autocycling oscillators);
    # the medium remains relay-conductive. Pass a_medium explicitly to override.
    if self_organized and a_medium is None:
        a_medium = params.a_relay
    ef = ExcitableField.create(w, "camp", params_field, a=params_field.a_relay,
                               self_organized=self_organized, type_a=type_a,
                               a_medium=a_medium)
    placements, (ci, cj) = _placements(lattice, seed, n_prestalk, n_prespore,
                                       n_autocycling)
    cx, cy = ORIGIN + ci * PITCH + BLOCK[0] // 2, ORIGIN + cj * PITCH + BLOCK[1] // 2
    ids = {AUTO: [], PRESTALK: [], PRESPORE: []}
    if self_organized:
        # ONE solid AUTO slab nucleus at centre (sustaining oscillator); skip the
        # scattered small AUTO cells and any prestalk/prespore overlapping the slab.
        L = int(nucleus_size)
        sx0, sy0, sx1, sy1 = cx - L // 2, cy - L // 2, cx - L // 2 + L, cy - L // 2 + L
        acid = w.add_cell(AUTO, float(L * L * BLOCK[2]), LAMBDA_V, S_TARGET, LAMBDA_S)
        w.seed_block(acid, sx0, sy0, 0, sx1, sy1, BLOCK[2])
        ids[AUTO].append(acid)
        seed_list = []
        for (i, j), t in placements:
            if t == AUTO:
                continue
            bx0, by0 = ORIGIN + i * PITCH, ORIGIN + j * PITCH
            if bx0 < sx1 and bx0 + BLOCK[0] > sx0 and by0 < sy1 and by0 + BLOCK[1] > sy0:
                continue  # overlaps the nucleus slab
            seed_list.append(((i, j), t))
    else:
        seed_list = placements
    for (i, j), t in seed_list:
        cid = w.add_cell(t, V_TARGET, LAMBDA_V, S_TARGET, LAMBDA_S)
        x0, y0 = ORIGIN + i * PITCH, ORIGIN + j * PITCH
        w.seed_block(cid, x0, y0, 0, x0 + BLOCK[0], y0 + BLOCK[1], BLOCK[2])
        ids[t].append(cid)
    for a in range(6):
        for b in range(a, 6):
            w.set_contact(a, b, _J(a, b, j_km, j_pm))
    if signal_gated:
        # The engine LOCKS all contact energies at finalize (post-finalize set_contact
        # is a no-op), so the QUIESCENT type's stiff contacts -- the motility-freeze
        # lever -- MUST be registered here, before finalize. Only adds QUIESCENT's row
        # (types 0..11 vs 11); existing 0-5 values are unchanged, so with signal_gated
        # OFF nothing here runs and the default path is byte-identical.
        install_quiescent_type(w, ef, j=quiescent_j)
    if pre_finalize_hook is not None:
        # Last pre-finalize window: the engine LOCKS contacts (and forbids add_cell)
        # at finalize, so a caller that relies on later-appearing types -- the
        # differentiated culmination types 6-10 whose adhesion is otherwise set
        # post-finalize as a NO-OP, or a reserved acellular-sheath type that must be
        # minted now -- declares those contacts / reserves those cells HERE. Called
        # with (world, excitable_field, (cx, cy)). Default None keeps study #1 / the
        # pacemaker path byte-identical (no extra cells or contacts registered).
        pre_finalize_hook(w, ef, (cx, cy))
    w.finalize(seed)
    # External pacemaker only in fixed-clock mode. Self-organized mode drives the
    # waves from the autocycling oscillator cells, so it registers no pacemaker
    # (pace=False here is still honoured as the no-cell-oscillation control if the
    # caller wants it, by passing self_organized=True with a no-osc type_a).
    if pace and not self_organized:  # pace=False: no_wave control (no cAMP source)
        for z in range(BLOCK[2]):
            ef.pacemaker((cx, cy, z), period=period, radius=3)
    wcs = [WavefrontChemotaxis(w, ef, params, responsive_type=r, refractory_type=f,
                               lambda_chemo=DEFAULT_LAMBDA_CHEMO, cell_ids=ids[t], gated=gated)
           for t, r, f in ((PRESTALK, PRESTALK, PRESTALK_REFR),
                           (PRESPORE, PRESPORE, PRESPORE_REFR))]
    chem = _Chemotaxis(w, ef, wcs, ids, (cx, cy))
    chem.pace, chem.period, chem.follow_after = pace, period, follow_after
    chem.signal_gated = signal_gated   # QUIESCENT type already registered pre-finalize
    return w, ef, chem, ids


class _Chemotaxis:
    """Drives one shared field step + both kinds' gates + one CPM step."""

    def __init__(self, world, ef, wcs, ids, centre):
        self.world, self.ef, self.wcs, self.ids, self.centre = world, ef, wcs, ids, centre

    t = 0
    follow_after = None   # MCS from which the pacemaker tracks the autocycling cells
    light = None          # phototaxis optics config (None = OFF; study #1 unchanged)
    signal_gated = False  # signal-gated MOTILITY (opt-in; OFF = study #1 byte-identical)

    def enable_light(self, *, coupling, direction=(1.0, 0.0, 0.0), onset=0,
                     every=10, n_slug=None, smooth=None):
        """Turn on the optical-lens phototaxis coupling (default OFF).

        From ``onset`` MCS, every ``every`` MCS the slug body is refracted into a
        focused-light field (``phototaxis_optics.focused_light``) and fed to the
        excitable medium as a local excitability gain of magnitude ``coupling``
        (added to ``a`` at lit voxels). ``direction`` is the lateral beam (+x)."""
        self.light = dict(coupling=float(coupling), direction=tuple(direction),
                          onset=int(onset), every=int(every),
                          n_slug=n_slug, smooth=smooth)

    def _apply_light(self):
        from .phototaxis_optics import N_SLUG, SMOOTH, focused_light, occupied_mask
        cfg = self.light
        mask = occupied_mask(self.world)
        fl = focused_light(mask, cfg["direction"],
                           n_slug=cfg["n_slug"] or N_SLUG,
                           smooth=cfg["smooth"] or SMOOTH)
        self.ef.set_light_a(cfg["coupling"] * fl.ravel())

    def follow_autocycling(self):
        """Re-centre the pacemaker on the autocycling cells' COM (3 z-layers, r=3)."""
        coms = self.world.cell_coms()
        p = np.mean([coms[i] for i in self.ids[AUTO]], axis=0)
        nx, ny, nz = self.world.dims()
        x, y = int(round(min(max(p[0], 0), nx - 1))), int(round(min(max(p[1], 0), ny - 1)))
        z0 = int(round(min(max(p[2], 1), nz - 2))) - 1
        self.ef._pacemakers = [((x, y, z), self.period, 3, 1.0)
                               for z in range(z0, z0 + BLOCK[2])]

    def step(self):
        if (self.pace and self.follow_after is not None and self.t >= self.follow_after
                and self.t % 20 == 0):
            self.follow_autocycling()
        if self.light is not None and self.t >= self.light["onset"] \
                and self.t % self.light["every"] == 0:
            self._apply_light()
        # world.step(1) below diffuses the field once; the pacemaker path keeps the
        # field's own diffusion too (ef.step default advance=True) so the study-#1
        # substrate is byte-identical, but the SELF-ORGANIZED oscillator must self-
        # excite from rest and is quenched by diffusing twice per MCS -- so there the
        # field diffuses exactly once (advance=False -> world.step owns diffusion).
        self.ef.step(advance=not self.ef.self_organized)
        for wc in self.wcs:
            wc.gate()
        if self.signal_gated:
            self._gate_motility()
        self.world.step(1)
        self.t += 1

    def _gate_motility(self):
        """Signal-gated motility (M1), once per MCS. Called after the wavefront gate
        set each cell's responsive/refractory type and BEFORE ``world.step`` proposes
        this MCS's copy attempts, so suppression takes effect this step. Switches the
        off-wavefront (refractory) cells to the stiff QUIESCENT type; on-wavefront
        cells keep normal motility + chemotaxis. Reads only the cAMP-derived gate
        result (see ``quiesce_off_wavefront`` -- anti-goal guard). Only reached when
        ``signal_gated`` is True, so the default path is untouched.

        The engine exposes no per-cell temperature / copy-acceptance hook (temperature
        is a constructor-only global), so this Python-side type-switch to a stiff type
        is the motility seam; QUIESCENT_J is the Task-3 calibration knob."""
        quiesce_off_wavefront(self.world, self.wcs)


def aggregation_metrics(world, ids, centre, r_core=8.0):
    """Honest directional metrics from the real simulator state.

    mean_dist: mean xy distance of prestalk+prespore centres-of-mass to the
        centre column (streaming inward => decreases).
    core_density: fraction of the lattice voxels in the central column
        (xy radius <= r_core, all z) occupied by any cell (mound => increases).
    core_zextent: highest occupied z layer + 1 within that column (piling up).
    n_core: number of chemotactic cells whose COM is within r_core.
    """
    coms = world.cell_coms()
    cx, cy = centre
    mov = ids[PRESTALK] + ids[PRESPORE]
    d = np.array([np.hypot(coms[i][0] - cx, coms[i][1] - cy) for i in mov])
    nx, ny, nz = world.dims()
    owner = np.asarray(world.snapshot()).reshape(nz, ny, nx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    col = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r_core ** 2
    occ = (owner > 0)[:, col]            # (nz, n_col_sites)
    layers = np.nonzero(occ.any(axis=1))[0]
    return {"mean_dist": float(d.mean()),
            "core_density": float(occ.mean()),
            "core_zextent": int(layers.max() + 1) if len(layers) else 0,
            "n_core": int((d <= r_core).sum())}
