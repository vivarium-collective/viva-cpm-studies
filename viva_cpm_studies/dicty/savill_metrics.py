"""Measurement functions for the Savill & Hogeweg 1997 pre-registered tests.

Input conventions (produced by ``savill_run.run_condition``):
  coms     (T, N, 3) float, centre of mass per recorded sample, row = CELL ID
           (row 0 = medium, ignored).
  types    (N,) int, kind of each cell by id (type codes of savill_aggregation;
           refractory twins 4/5 count as their responsive kind).
  volumes  (T, N) float, voxel volume per cell id.
  field    (T,) cAMP at the centre site, or (T, nsites) whole-lattice series.

TIME SCALE: Savill & Hogeweg convert 1 MCS = 0.3 s (used by wave_period).
"""
from __future__ import annotations

import numpy as np

from .savill_aggregation import (AUTO, PRESPORE, PRESPORE_REFR, PRESTALK,
                                 PRESTALK_REFR)

SECONDS_PER_MCS = 0.3
_PRESTALK = (PRESTALK, PRESTALK_REFR)
_PRESPORE = (PRESPORE, PRESPORE_REFR)


def _mask(types, codes):
    t = np.asarray(types)
    return np.isin(t, codes)


# ------------------------------------------------------------------ wave period
def camp_wave_period(field_series, dims, centre, *, sample_every=1,
                     seconds_per_mcs=SECONDS_PER_MCS, min_amp=0.2):
    """Mean cAMP wave period at ``centre`` in minutes/wave (nan if < 2 waves).

    ``field_series``: (T,) values already at the centre, or (T, nx*ny*nz)
    snapshots (centre = (x, y) or (x, y, z), site x + y*nx + z*nx*ny; z=0 if
    omitted). ``sample_every`` = MCS between samples. A wave = upward crossing
    of the half-range level (min_amp: ignore series whose range is below it,
    i.e. no waves). Period = mean spacing of upward crossings."""
    f = np.asarray(field_series, dtype=float)
    if f.ndim == 2:
        nx, ny, nz = dims
        x, y = int(round(centre[0])), int(round(centre[1]))
        z = int(centre[2]) if len(centre) > 2 else 0
        f = f[:, x + y * nx + z * nx * ny]
    if f.size < 3 or (f.max() - f.min()) < min_amp:
        return float("nan")
    lev = 0.5 * (f.max() + f.min())
    up = np.nonzero((f[:-1] < lev) & (f[1:] >= lev))[0]
    if len(up) < 2:
        return float("nan")
    # linear interpolation of the crossing time (in samples)
    t = up + (lev - f[up]) / (f[up + 1] - f[up])
    return float(np.diff(t).mean() * sample_every * seconds_per_mcs / 60.0)


# ------------------------------------------------------------------ composition
def initial_composition(types_by_cell):
    """{'n_autocycling', 'n_prestalk', 'n_prespore', 'prestalk_fraction'}.

    prestalk_fraction = prestalk / (prestalk + prespore), i.e. of the
    NON-autocycling cells. ``types_by_cell``: type code per cell id (row 0 =
    medium/ignored allowed) or a list of codes."""
    t = np.asarray(types_by_cell)
    ns, np_, na = (int(_mask(t, _PRESTALK).sum()), int(_mask(t, _PRESPORE).sum()),
                   int((t == AUTO).sum()))
    frac = ns / (ns + np_) if (ns + np_) else float("nan")
    return {"n_autocycling": na, "n_prestalk": ns, "n_prespore": np_,
            "prestalk_fraction": frac}


# ------------------------------------------------------------------ volume
def mean_cell_volume(volumes_series, target_V, types=None, burn_in=0):
    """Mean cell volume over the run as a fraction of target_V.

    volumes_series (T, N) (or (T,) / (N,)); medium (col 0) must be excluded by
    the caller or via ``types`` (only cells with type != 0 are averaged).
    ``burn_in``: number of leading samples dropped (seed-block relaxation)."""
    v = np.atleast_2d(np.asarray(volumes_series, dtype=float))[burn_in:]
    if types is not None:
        v = v[:, np.asarray(types) != 0]
    return float(v.mean() / target_V)


# ------------------------------------------------------------------ sorting
ANTERIOR_QUANTILE = 2.0 / 3.0


def prestalk_anterior_fraction(coms, types, axis=2, *, centre_xy=None, r_agg=10.0,
                               quantile=ANTERIOR_QUANTILE):
    """Time series of the fraction of prestalk cells in the ANTERIOR region.

    DECLARED DEFINITIONS (modeling decision, not paper-stated)
      aggregate: all cells (autocycling + prestalk + prespore) whose COM lies
        within ``r_agg`` xy-voxels of ``centre_xy`` (all cells if centre_xy is
        None). Re-evaluated every sample.
      anterior axis: ``axis`` = 0/1/2 (default 2 = z, the mound's height; the
        mound apex = the paper's tip/front) or a 3-vector (projection).
      anterior region: aggregate cells whose coordinate along the axis is in the
        top third of the aggregate (>= the ``quantile`` = 2/3 quantile of ALL
        aggregate cells' coordinates at that time). By construction ~1/3 of all
        cells are anterior, so 1/3 is the unsorted (chance) level.
      fraction = (# prestalk in aggregate AND anterior) / (# prestalk in
        aggregate). nan when the aggregate holds < 3 cells or no prestalk.
    """
    coms = np.asarray(coms, dtype=float)
    t = np.asarray(types)
    cells = np.nonzero(t != 0)[0]
    ps = _mask(t, _PRESTALK)
    ax = (np.eye(3)[axis] if np.isscalar(axis) else np.asarray(axis, float) / np.linalg.norm(axis))
    out = []
    for frame in coms:
        pos = frame[cells]
        keep = np.ones(len(cells), bool)
        if centre_xy is not None:
            keep = np.hypot(pos[:, 0] - centre_xy[0], pos[:, 1] - centre_xy[1]) <= r_agg
        c = cells[keep]
        if len(c) < 3:
            out.append(float("nan")); continue
        proj = frame[c] @ ax
        ant = proj >= np.quantile(proj, quantile)
        isp = ps[c]
        out.append(float((ant & isp).sum() / isp.sum()) if isp.any() else float("nan"))
    return out


# ------------------------------------------------------------------ aggregation
def aggregation_progress(coms, centre, types=None, r_core=8.0):
    """{'mean_dist', 'core_occupancy', 'n_core', 'r_core'} series over samples.

    Over the chemotactic (prestalk + prespore) cells (all non-medium cells if
    ``types`` is None):
      mean_dist      mean xy distance of COM to the centre column (falls as
                     cells stream in).
      n_core         number of those cells with xy COM distance <= r_core.
      core_occupancy n_core / n_cells: fraction of motile cells inside the core
                     column. (Differs from the spike's voxel-occupancy
                     ``core_density``, which needs the lattice snapshot; this is
                     the COM-based analogue recordable for every sample.)"""
    coms = np.asarray(coms, dtype=float)
    if types is None:
        sel = np.arange(1, coms.shape[1])
    else:
        t = np.asarray(types)
        sel = np.nonzero(_mask(t, _PRESTALK + _PRESPORE))[0]
    d = np.hypot(coms[:, sel, 0] - centre[0], coms[:, sel, 1] - centre[1])
    n_core = (d <= r_core).sum(axis=1)
    return {"mean_dist": d.mean(axis=1).tolist(),
            "core_occupancy": (n_core / len(sel)).tolist(),
            "n_core": n_core.tolist(), "r_core": r_core}


# ------------------------------------------------------------------ DIAGNOSTICS
# DIAGNOSTIC readouts (NOT test observables; the locked behavior_tests do not use
# them). Added to discriminate "sorting is real but the anterior metric cannot
# see it" (tip/radial sorting) from "no sorting at this scale/duration".
# prestalk = {PRESTALK, PRESTALK_REFR}, prespore = {PRESPORE, PRESPORE_REFR};
# autocycling cells are excluded from both groups.
def tip_sorting(coms, types, centre, *, r_agg=12.0, top_q=0.75):
    """DIAGNOSTIC. Height (z) sorting of prestalk vs prespore over time.

    Aggregate = prestalk+prespore cells whose xy COM is within ``r_agg`` of
    ``centre`` (re-evaluated each sample). Returns series dict:
      z_prestalk, z_prespore  mean z of each group in the aggregate
      dz                      z_prestalk - z_prespore (>0: prestalk above = tip)
      top_frac                fraction of prestalk in the top quartile of the
                              aggregate's z (>= ``top_q`` quantile); chance 0.25
      n_agg                   aggregate size
    nan where a group is empty in the aggregate."""
    coms = np.asarray(coms, dtype=float); t = np.asarray(types)
    ps, pp = _mask(t, _PRESTALK), _mask(t, _PRESPORE)
    out = {k: [] for k in ("z_prestalk", "z_prespore", "dz", "top_frac", "n_agg")}
    nan = float("nan")
    for f in coms:
        d = np.hypot(f[:, 0] - centre[0], f[:, 1] - centre[1])
        a = (ps | pp) & (d <= r_agg)
        a_s, a_p = a & ps, a & pp
        zs = f[a_s, 2].mean() if a_s.any() else nan
        zp = f[a_p, 2].mean() if a_p.any() else nan
        if a.sum() >= 3 and a_s.any():
            top = f[a, 2] >= np.quantile(f[a, 2], top_q)
            tf = float(top[ps[a]].mean())
        else:
            tf = nan
        for k, v in (("z_prestalk", zs), ("z_prespore", zp), ("dz", zs - zp),
                     ("top_frac", tf), ("n_agg", int(a.sum()))):
            out[k].append(float(v) if k != "n_agg" else v)
    return out


def radial_sorting(coms, types, centre, *, r_core=8.0):
    """DIAGNOSTIC. Core-vs-shell sorting of prestalk vs prespore over time.

    Uses all prestalk/prespore cells; distance = xy COM distance to ``centre``
    (same convention as ``aggregation_progress``). Returns series dict:
      d_prestalk, d_prespore  mean distance of each group
      dd                      d_prestalk - d_prespore (<0: prestalk nearer core)
      core_prestalk, core_prespore  fraction of each group within ``r_core``
      core_diff               core_prestalk - core_prespore (>0: prestalk to core)"""
    coms = np.asarray(coms, dtype=float); t = np.asarray(types)
    ps, pp = _mask(t, _PRESTALK), _mask(t, _PRESPORE)
    d = np.hypot(coms[:, :, 0] - centre[0], coms[:, :, 1] - centre[1])
    dps, dpp = d[:, ps], d[:, pp]
    cps, cpp = (dps <= r_core).mean(axis=1), (dpp <= r_core).mean(axis=1)
    return {"d_prestalk": dps.mean(axis=1).tolist(), "d_prespore": dpp.mean(axis=1).tolist(),
            "dd": (dps.mean(axis=1) - dpp.mean(axis=1)).tolist(),
            "core_prestalk": cps.tolist(), "core_prespore": cpp.tolist(),
            "core_diff": (cps - cpp).tolist()}


def edge_gain(series, frac=0.2):
    """(first-fifth mean, last-fifth mean, last - first) of a series."""
    s = np.asarray(series, dtype=float)
    k = max(1, int(len(s) * frac))
    if np.isnan(s).all():
        return float("nan"), float("nan"), float("nan")
    a, b = float(np.nanmean(s[:k])), float(np.nanmean(s[-k:]))
    return a, b, b - a


# ------------------------------------------------------------------ stages
def _components(pos, link):
    n = len(pos)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) <= link
    seen, comps = np.zeros(n, bool), []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop(); comp.append(u)
            for v in np.nonzero(d[u] & ~seen)[0]:
                seen[v] = True; stack.append(v)
        comps.append(comp)
    return comps


def inward_movers(prev_xy, cur_xy, centre, *, min_disp=3.0, max_angle_deg=40.0, r_core=8.0):
    """Boolean mask of cells outside the core whose displacement prev->cur is
    >= min_disp voxels and within max_angle_deg of the direction to the centre."""
    disp = cur_xy - prev_xy
    rad = np.asarray(centre, float) - cur_xy
    dn, rn = np.linalg.norm(disp, axis=1), np.linalg.norm(rad, axis=1)
    cos = (disp * rad).sum(axis=1) / np.maximum(dn * rn, 1e-9)
    return (rn > r_core) & (dn >= min_disp) & (cos >= np.cos(np.radians(max_angle_deg)))


def has_stream(pos_xy, centre, *, link=8.0, min_cells=4, min_elong=2.5, max_angle_deg=40.0):
    """True if the given cell positions (typically ``inward_movers``) contain a
    stream: a connected component (COM links <= link, >= min_cells cells) that
    is elongated (PCA eigenvalue ratio >= min_elong) with its principal axis
    within max_angle_deg of the direction to the centre. (A static-position
    criterion does not work here: at ~44% coverage the whole monolayer is one
    connected component, so streams are identified by coherent inward motion.)"""
    pos = np.asarray(pos_xy, float)
    if len(pos) < min_cells:
        return False
    for comp in _components(pos, link):
        if len(comp) < min_cells:
            continue
        p = pos[comp]
        m = p.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov((p - m).T))
        if ev[1] < 1e-9 or ev[1] / max(ev[0], 1e-9) < min_elong:
            continue
        rad = np.asarray(centre, float) - m
        nr = np.linalg.norm(rad)
        if nr < 1e-9:
            continue
        cosang = abs(float(evec[:, 1] @ rad) / nr)
        if np.degrees(np.arccos(min(1.0, cosang))) <= max_angle_deg:
            return True
    return False


def developmental_stages(coms, types, centre, *, zextent=None, r_core=8.0,
                         mound_fraction=0.5, mound_zextent=6, window=10, **stream_kw):
    """First sample index of each reachable stage and whether they are ordered.

    monolayer  sample 0 (cells seeded as a ground monolayer).
    streams    first sample (>= ``window``) where the cells that moved inward
               over the last ``window`` samples (``inward_movers``) form an
               elongated radially aligned chain (``has_stream``).
    mound      first sample where >= mound_fraction of motile cells are inside
               r_core AND (if ``zextent`` given: core z-extent series, layers)
               zextent >= mound_zextent (2x the 3-layer seed height: piled up,
               not a flat disc).
    fall, slug: NOT detected here -- they need gravity (deferred, see
    ``slug_stage_todo``). Returns {'monolayer': 0, 'streams': i|None,
    'mound': j|None, 'ordered': bool|None} where ordered = streams < mound
    (None if either missing)."""
    coms = np.asarray(coms, dtype=float)
    t = np.asarray(types)
    mot = _mask(t, _PRESTALK + _PRESPORE)
    streams = mound = None
    prog = aggregation_progress(coms, centre, t, r_core)
    for i, frame in enumerate(coms):
        if streams is None and i >= window:
            prev, cur = coms[i - window][mot][:, :2], frame[mot][:, :2]
            mv = inward_movers(prev, cur, centre, r_core=r_core)
            if has_stream(cur[mv], centre, **stream_kw):
                streams = i
        ok_z = zextent is None or zextent[i] >= mound_zextent
        if mound is None and prog["core_occupancy"][i] >= mound_fraction and ok_z:
            mound = i
    ordered = None if (streams is None or mound is None) else streams < mound
    return {"monolayer": 0, "streams": streams, "mound": mound, "ordered": ordered}


# ------------------------------------------------------------------ deferred
def slug_stage_todo(*args, **kwargs):
    """DEFERRED: mound fall + migrating slug stages and slug cAMP propagation
    direction / net COM displacement (test: anterior->posterior waves). Needs a
    gravity run (set_gravity after ~25 waves), not yet performed."""
    raise NotImplementedError("fall/slug detection deferred: needs the gravity run")


def group_vs_single_speed(*args, **kwargs):
    """DEFERRED: Fig-4 harness -- group vs single-cell migration speed under
    imposed plane cAMP waves swept over J_cellmedium."""
    raise NotImplementedError("Fig-4 group-vs-single harness deferred")
