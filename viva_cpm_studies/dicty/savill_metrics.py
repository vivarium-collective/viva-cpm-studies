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
    fall, slug: see ``slug_com_displacement`` / ``slug_anterior_fraction``. Returns {'monolayer': 0, 'streams': i|None,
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


# ------------------------------------------------------------------ slug stage
LINK = 8.0          # xy COM link distance defining the aggregate (largest component)


def _cells(types):
    return np.nonzero(np.asarray(types) != 0)[0]


def aggregate_cells(frame, types, link=LINK):
    """Ids (non-medium) of the largest xy-connected group of cells (COM links <=
    ``link``). The slug = the aggregate; stragglers left behind are excluded."""
    cells = _cells(types)
    comps = _components(np.asarray(frame)[cells][:, :2], link)
    return cells[max(comps, key=len)]


def aggregate_com(coms, types, link=LINK):
    """(T, 3) COM of the aggregate (largest connected group) per sample."""
    coms = np.asarray(coms, float)
    return np.array([coms[k][aggregate_cells(coms[k], types, link)].mean(axis=0)
                     for k in range(len(coms))])


def slug_com_displacement(coms, types, start, end=None, *, link=LINK):
    """Net displacement of the aggregate COM over the slug phase [start, end].

    DECLARED: slug phase = samples ``start``..``end`` (default last); aggregate =
    largest xy-connected cell group per sample. Returns
      net_xy      (dx, dy) ground-plane displacement of the aggregate COM
      displacement |net_xy| in voxels (the net FORWARD displacement; the crawl
                  direction is defined by it)
      direction   unit 3-vector (dx, dy, 0)/|net_xy| = the slug's forward (anterior) axis
      path_length summed step lengths of the COM track; straightness = disp/path
      speed       displacement per MCS-sample is left to the caller (needs steps)
      aggregate_fraction  mean fraction of cells inside the aggregate in the phase
    """
    coms = np.asarray(coms, float)
    end = len(coms) - 1 if end is None else end
    com = aggregate_com(coms[start:end + 1], types, link)
    net = com[-1] - com[0]
    d = float(np.hypot(net[0], net[1]))
    direction = np.array([net[0] / d, net[1] / d, 0.0]) if d > 1e-9 else np.array([0.0, 0, 0])
    path = float(np.hypot(*np.diff(com[:, :2], axis=0).T).sum())
    n = len(_cells(types))
    frac = float(np.mean([len(aggregate_cells(f, types, link)) / n for f in coms[start:end + 1]]))
    return {"net_xy": (float(net[0]), float(net[1])), "displacement": d,
            "direction": direction, "path_length": path,
            "straightness": d / path if path > 1e-9 else float("nan"),
            "aggregate_fraction": frac, "n_samples": int(len(com))}


def slug_elongation(coms, types, start, end=None, *, link=LINK):
    """Mean xy PCA eigenvalue ratio (long/short) of the aggregate COM cloud over
    the slug phase and the mean |cos| between its long axis and the crawl axis."""
    coms = np.asarray(coms, float)
    end = len(coms) - 1 if end is None else end
    crawl = slug_com_displacement(coms, types, start, end, link=link)["direction"]
    el, al = [], []
    for f in coms[start:end + 1]:
        p = f[aggregate_cells(f, types, link)][:, :2]
        ev, evec = np.linalg.eigh(np.cov((p - p.mean(0)).T))
        el.append(ev[1] / max(ev[0], 1e-9))
        al.append(abs(float(evec[:, 1] @ crawl[:2])))
    return {"elongation": float(np.mean(el)), "axis_alignment": float(np.mean(al))}


def slug_anterior_fraction(coms, types, start, *, onset=0, link=LINK,
                           quantile=ANTERIOR_QUANTILE, end=None):
    """SLUG-AWARE ``prestalk_anterior_fraction`` series (same definition and
    locked observable; only the geometry of the declared anterior region changes).

    DECLARED ANTERIOR REGION (modeling decision, not paper-stated):
      aggregate = largest xy-connected cell group (``aggregate_cells``), re-
        evaluated every sample (so stragglers do not dilute the slug);
      before the slug phase (samples < ``start``): axis = z (mound apex), as in
        ``prestalk_anterior_fraction``;
      slug phase (samples >= ``start``): axis = the crawl direction of the
        aggregate COM over [start, end] (``slug_com_displacement``); anterior =
        the LEADING THIRD of the aggregate along that axis (>= 2/3 quantile of the
        aggregate's coordinates). Chance level = 1/3.
    nan when the aggregate has < 3 cells or no prestalk.
    """
    coms = np.asarray(coms, float)
    t = np.asarray(types)
    ps = _mask(t, _PRESTALK)
    crawl = slug_com_displacement(coms, types, start, end, link=link)["direction"]
    out = []
    for k, f in enumerate(coms):
        c = aggregate_cells(f, types, link)
        isp = ps[c]
        if len(c) < 3 or not isp.any():
            out.append(float("nan")); continue
        ax = crawl if (k >= start and np.linalg.norm(crawl) > 0) else np.array([0, 0, 1.0])
        proj = f[c] @ ax
        ant = proj >= np.quantile(proj, quantile)
        out.append(float((ant & isp).sum() / isp.sum()))
    return out


def slug_anterior_null(coms, types, start, *, frames=None, n_shuffle=1000, seed=0,
                       link=LINK, quantile=ANTERIOR_QUANTILE):
    """Label-shuffle null for the slug-phase anterior fraction.

    Permutes the prestalk/prespore labels among the non-autocycling cells (positions
    and the crawl axis fixed) and recomputes the mean anterior fraction over
    ``frames`` (default: the last fifth of samples). Returns {'observed', 'null_mean',
    'null_sd', 'z', 'p_upper'}; also 'rear' = fraction of prestalk in the TRAILING
    third (sign-free check: a sorting that is real but sits at the wrong end shows
    up there)."""
    coms = np.asarray(coms, float); t = np.asarray(types)
    n = len(coms)
    frames = list(range(n - max(1, n // 5), n)) if frames is None else list(frames)
    crawl = slug_com_displacement(coms, types, start, None, link=link)["direction"]
    ps_all = _mask(t, _PRESTALK); mov = _mask(t, _PRESTALK + _PRESPORE)
    pool = np.nonzero(mov)[0]; n_ps = int(ps_all.sum())
    ant_m, rear_m = [], []
    for k in frames:
        f = coms[k]; c = aggregate_cells(f, types, link)
        proj = f[c] @ crawl
        ant_m.append(dict(zip(c, proj >= np.quantile(proj, quantile))))
        rear_m.append(dict(zip(c, proj <= np.quantile(proj, 1 - quantile))))

    def score(ps_ids, masks):
        v = []
        for m in masks:
            inn = [i for i in ps_ids if i in m]
            if inn:
                v.append(sum(m[i] for i in inn) / len(inn))
        return float(np.mean(v)) if v else float("nan")
    obs = score(np.nonzero(ps_all)[0], ant_m)
    rear = score(np.nonzero(ps_all)[0], rear_m)
    rng = np.random.default_rng(seed)
    null = np.array([score(rng.choice(pool, n_ps, replace=False), ant_m) for _ in range(n_shuffle)])
    sd = float(null.std())
    return {"observed": obs, "rear": rear, "null_mean": float(null.mean()), "null_sd": sd,
            "z": (obs - float(null.mean())) / sd if sd > 0 else float("nan"),
            "p_upper": float((null >= obs).mean())}


def fall_index(zextent, steps, onset, *, mound_zextent=6):
    """First sample index >= onset at which the core z-extent (layers) has dropped
    below ``mound_zextent`` (the mound has toppled / flattened); None if never or if
    the mound was not tall at the onset."""
    z = np.asarray(zextent); st = np.asarray(steps)
    i0 = int(np.searchsorted(st, onset))
    if i0 >= len(z) or z[i0] < mound_zextent:
        return None
    below = np.nonzero(z[i0:] < mound_zextent)[0]
    return int(i0 + below[0]) if len(below) else None


def monotone_rise(series, blocks=5):
    """(spearman of block means vs block index, first-block mean, last-block mean)."""
    s = np.asarray(series, float)
    s = s[~np.isnan(s)]
    if len(s) < blocks:
        return float("nan"), float("nan"), float("nan")
    b = np.array([x.mean() for x in np.array_split(s, blocks)])
    r = np.argsort(np.argsort(b)).astype(float); x = np.arange(blocks, dtype=float)
    rho = float(np.corrcoef(r, x)[0, 1]) if r.std() > 0 else float("nan")
    return rho, float(b[0]), float(b[-1])


def wave_axis_direction(field_xy, field_steps, coms, steps, types, start, *, end=None,
                        link=LINK, half_width=6.0, window=400, level=0.5):
    """Direction of cAMP wave propagation along the slug's long (crawl) axis.

    DECLARED: slug axis = crawl direction (``slug_com_displacement``). For each
    cAMP map in the slug phase (z-max field, ``field_xy`` (T, ny, nx), recorded at
    ``field_steps`` MCS; COMs at ``steps``) the aggregate COM is interpolated, every
    lattice column within ``half_width`` voxels of the slug axis line is given its
    axial coordinate s, and the field is averaged over the ANTERIOR third and the
    POSTERIOR third of the slug's cell extent (s-range of the aggregate's cells).
    Per wave: the time each region's mean field first crosses ``level`` x the
    series maximum upward; a wave is paired if both crossings fall within
    ``window`` MCS. lag = t_posterior - t_anterior (> 0: wave reached the front
    first, i.e. travels anterior -> posterior). Returns
      direction 'anterior_to_posterior' | 'posterior_to_anterior' | 'none'
      mean_lag_mcs, n_waves, frac_anterior_first, per_wave_lags."""
    coms = np.asarray(coms, float)
    steps = np.asarray(steps); fs = np.asarray(field_steps)
    end = len(coms) - 1 if end is None else end
    info = slug_com_displacement(coms, types, start, end, link=link)
    ax = info["direction"][:2]
    ny, nx = field_xy.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    sel = (fs >= steps[start]) & (fs <= steps[end])
    ant, post, tt = [], [], []
    for k in np.nonzero(sel)[0]:
        # interpolate aggregate cells' positions at this field step
        j = int(np.clip(np.searchsorted(steps, fs[k]), 1, len(steps) - 1))
        a = (fs[k] - steps[j - 1]) / max(steps[j] - steps[j - 1], 1)
        f = (1 - a) * coms[j - 1] + a * coms[j]
        c = aggregate_cells(coms[j], types, link)
        p = f[c][:, :2]; m = p.mean(0)
        sc = (p - m) @ ax
        lo, hi = sc.min(), sc.max(); third = (hi - lo) / 3.0
        dx, dy = xx + 0.5 - m[0], yy + 0.5 - m[1]
        s = dx * ax[0] + dy * ax[1]
        perp = np.abs(-dx * ax[1] + dy * ax[0])
        line = perp <= half_width
        A = line & (s >= hi - third) & (s <= hi)
        P = line & (s <= lo + third) & (s >= lo)
        if not A.any() or not P.any():
            continue
        fr = field_xy[k].astype(float)
        ant.append(fr[A].mean()); post.append(fr[P].mean()); tt.append(fs[k])
    out = {"direction": "none", "mean_lag_mcs": float("nan"), "n_waves": 0,
           "frac_anterior_first": float("nan"), "per_wave_lags": []}
    if len(tt) < 3:
        return out
    ant, post, tt = np.array(ant), np.array(post), np.array(tt, float)

    def up(series):
        lev = level * series.max()
        if series.max() <= 1e-6:
            return np.array([])
        i = np.nonzero((series[:-1] < lev) & (series[1:] >= lev))[0]
        return tt[i] + (lev - series[i]) / (series[i + 1] - series[i]) * (tt[i + 1] - tt[i])
    ta, tp = up(ant), up(post)
    lags = []
    for x in ta:
        if len(tp):
            y = tp[np.argmin(np.abs(tp - x))]
            if abs(y - x) <= window:
                lags.append(float(y - x))
    if not lags:
        return out
    out.update(n_waves=len(lags), per_wave_lags=lags, mean_lag_mcs=float(np.mean(lags)),
               frac_anterior_first=float(np.mean(np.array(lags) > 0)))
    m = float(np.median(lags))
    out["direction"] = ("anterior_to_posterior" if m > 0 else
                        "posterior_to_anterior" if m < 0 else "none")
    return out


# ------------------------------------------------------------------ phototaxis
def slug_heading_turn(coms, types, start, light_dir=(1.0, 0.0), *, end=None, link=LINK):
    """Net migration heading of the slug and the signed turn TOWARD the light axis.

    Slug phase = aggregate-COM track over samples [start, end] (default last),
    split into a first and second half. Headings are the net COM displacement in
    each half. ``light_dir`` is the lateral beam direction in the ground plane
    (+x in the spike). Signed angle from the light axis to a heading is in
    (-180, 180]; ``turn_toward_light_deg`` = |angle(first half)| - |angle(second
    half)|, so POSITIVE means the slug rotated its heading TOWARD the light axis
    over the phase, negative = away. Returns a dict:
      net_heading        unit xy 2-vector of the whole-phase net displacement
      net_angle_to_light_deg  angle between net heading and light axis (unsigned)
      turn_toward_light_deg   first-half |angle| minus second-half |angle|
      turn_signed_deg    second-half minus first-half SIGNED angle-from-light
                         (sign = turn direction: + = counter-clockwise from light)
      heading_first/heading_second  the half headings (unit xy)
      net_displacement   |net_xy| in voxels (0 -> headings undefined/nan)
    """
    com = aggregate_com(np.asarray(coms, float), types, link)
    end = len(com) - 1 if end is None else end
    seg = com[start:end + 1, :2]
    nan = float("nan")
    out = {"net_heading": (nan, nan), "net_angle_to_light_deg": nan,
           "turn_toward_light_deg": nan, "turn_signed_deg": nan,
           "heading_first": (nan, nan), "heading_second": (nan, nan),
           "net_displacement": 0.0}
    if len(seg) < 3:
        return out
    L = np.asarray(light_dir, float)[:2]
    L = L / max(np.linalg.norm(L), 1e-12)
    mid = len(seg) // 2
    v1, v2 = seg[mid] - seg[0], seg[-1] - seg[mid]
    vnet = seg[-1] - seg[0]

    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.array([nan, nan])

    def signed_angle_from_light(v):
        u = unit(v)
        if np.isnan(u).any():
            return nan
        # angle of u measured from L, positive = counter-clockwise, in degrees
        return float(np.degrees(np.arctan2(L[0] * u[1] - L[1] * u[0], L[0] * u[0] + L[1] * u[1])))

    a1, a2 = signed_angle_from_light(v1), signed_angle_from_light(v2)
    unet = unit(vnet)
    out["net_displacement"] = float(np.linalg.norm(vnet))
    out["heading_first"] = tuple(float(x) for x in unit(v1))
    out["heading_second"] = tuple(float(x) for x in unit(v2))
    if not np.isnan(unet).any():
        out["net_heading"] = (float(unet[0]), float(unet[1]))
        out["net_angle_to_light_deg"] = abs(signed_angle_from_light(vnet))
    if not (np.isnan(a1) or np.isnan(a2)):
        out["turn_toward_light_deg"] = abs(a1) - abs(a2)
        out["turn_signed_deg"] = a2 - a1
    return out


def light_distal_profile(light_field, mask, light_dir=(1.0, 0.0), *, nbins=12):
    """Focused-light intensity profile along the beam axis through the slug body.

    ``light_field`` (nz, ny, nx): the focused-light field (``phototaxis_optics``).
    ``mask`` (nz, ny, nx): the slug body (occupied voxels) at the same frame.
    Every lit body voxel is projected onto the beam axis ``light_dir`` (+x) and
    binned from the PROXIMAL edge (near the source) to the DISTAL edge (far side);
    the mean focused intensity per bin is the profile. The DISTAL edge is the paper's
    predicted focus. Returns:
      profile        length-``nbins`` mean intensity, bin 0 = proximal, -1 = distal
      bin_centers    fractional position 0 (proximal) .. 1 (distal)
      peak_frac      fractional axial position of the peak bin (1 = distal edge)
      distal_half_frac   fraction of total body light in the distal half (>0.5 => distal-weighted)
      com_frac       intensity-weighted mean fractional position (1 = distal)
      n_lit          number of lit body voxels
    All-nan profile when no body voxel is lit."""
    lf = np.asarray(light_field, float)
    m = np.asarray(mask, bool)
    L = np.asarray(light_dir, float)[:2]
    L = L / max(np.linalg.norm(L), 1e-12)
    nz, ny, nx = m.shape
    zz, yy, xx = np.nonzero(m)
    nan = float("nan")
    base = {"profile": [nan] * nbins, "bin_centers": [], "peak_frac": nan,
            "distal_half_frac": nan, "com_frac": nan, "n_lit": 0}
    if len(xx) == 0:
        return base
    s = (xx + 0.5) * L[0] + (yy + 0.5) * L[1]        # axial coordinate of each body voxel
    inten = lf[zz, yy, xx]
    lit = inten > 0
    base["n_lit"] = int(lit.sum())
    if not lit.any():
        return base
    s0, s1 = s.min(), s.max()
    span = max(s1 - s0, 1e-9)
    frac = (s - s0) / span                           # 0 proximal .. 1 distal
    edges = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(frac, edges) - 1, 0, nbins - 1)
    prof = np.full(nbins, nan)
    for b in range(nbins):
        sel = idx == b
        if sel.any():
            prof[b] = float(inten[sel].mean())
    centers = 0.5 * (edges[:-1] + edges[1:])
    peak_frac = float(centers[int(np.nanargmax(prof))]) if np.isfinite(prof).any() else nan
    wsum = inten.sum()
    com_frac = float((inten * frac).sum() / wsum) if wsum > 0 else nan
    distal_half = float(inten[frac >= 0.5].sum() / wsum) if wsum > 0 else nan
    return {"profile": [float(x) for x in prof], "bin_centers": [float(x) for x in centers],
            "peak_frac": peak_frac, "distal_half_frac": distal_half,
            "com_frac": com_frac, "n_lit": int(lit.sum())}


def wave_region_activity(c_series, steps, *, c_exc=0.1, seconds_per_mcs=SECONDS_PER_MCS):
    """cAMP wave activity of a region from its mean-activator time series.

    ``c_series`` (T,): mean activator c over a body region at sample times
    ``steps`` (MCS). The excitable medium fires as travelling pulses; the region's
    activity is summarised by:
      firing_rate   upward crossings of ``c_exc`` per 1000 MCS (wave frequency; a
                    faster/more-excitable region fires more often)
      mean_activity time-averaged c (stronger activation -> higher)
      peak          max c reached
    nan firing_rate if the series never crosses ``c_exc``."""
    c = np.asarray(c_series, float)
    st = np.asarray(steps, float)
    if c.size < 3:
        return {"firing_rate": float("nan"), "mean_activity": float("nan"), "peak": float("nan")}
    up = np.nonzero((c[:-1] < c_exc) & (c[1:] >= c_exc))[0]
    span_mcs = max(st[-1] - st[0], 1.0)
    return {"firing_rate": float(len(up) / span_mcs * 1000.0),
            "mean_activity": float(c.mean()), "peak": float(c.max())}


def wave_phase_lag(camp_distal, camp_proximal, steps, *, max_lag_frac=0.15):
    """Cross-correlation lag between the distal and proximal mean-activator series.

    Returns the lag (in MCS) at which ``camp_distal`` best matches ``camp_proximal``:
    POSITIVE = the distal series lags (wave reaches the proximal side first);
    NEGATIVE = the distal series LEADS (wave reaches the focused distal side first
    -- the signature of a faster/phase-advanced wave on the lit side). nan if either
    series is flat. ``max_lag_frac`` caps the search to +/- that fraction of length."""
    a = np.asarray(camp_distal, float); b = np.asarray(camp_proximal, float)
    st = np.asarray(steps, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 8 or a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
    n = a.size
    maxlag = max(1, int(n * max_lag_frac))
    lags = range(-maxlag, maxlag + 1)
    cc = [np.mean(a[max(0, L):n + min(0, L)] * b[max(0, -L):n + min(0, -L)]) for L in lags]
    best = list(lags)[int(np.argmax(cc))]
    dmcs = (st[m][1] - st[m][0]) if m.sum() > 1 else 1.0
    return float(best * dmcs)


def distal_proximal_speedup(camp_distal, camp_proximal, steps, *, c_exc=0.1):
    """Middle-link readout: is the cAMP wave faster/stronger on the DISTAL (lit,
    focused) side than the PROXIMAL side? Both are mean-activator series over the
    body's leading (distal, +light) and trailing (proximal) thirds. Returns the
    per-region ``wave_region_activity`` plus the distal-minus-proximal deltas and
    the firing-rate ratio. A positive ``firing_rate_delta`` / ratio > 1 means the
    focused distal side cycles faster -- the paper's light -> excitability -> wave
    speed-up link is expressed."""
    d = wave_region_activity(camp_distal, steps, c_exc=c_exc)
    p = wave_region_activity(camp_proximal, steps, c_exc=c_exc)
    fr_ratio = (d["firing_rate"] / p["firing_rate"]
                if p["firing_rate"] and np.isfinite(p["firing_rate"]) and p["firing_rate"] > 0
                else float("nan"))
    return {"distal": d, "proximal": p,
            "firing_rate_delta": d["firing_rate"] - p["firing_rate"],
            "firing_rate_ratio": fr_ratio,
            "mean_activity_delta": d["mean_activity"] - p["mean_activity"],
            "phase_lag_mcs": wave_phase_lag(camp_distal, camp_proximal, steps)}


def group_vs_single_speed(*args, **kwargs):
    """DEFERRED: Fig-4 harness -- group vs single-cell migration speed under
    imposed plane cAMP waves swept over J_cellmedium."""
    raise NotImplementedError("Fig-4 group-vs-single harness deferred")


# ------------------------------------------------------------------ culmination
# Reverse-fountain observables (study #3 SPIKE). Inputs: coms (T, N, 3) over the
# CULMINATION phase, steps (T,) MCS, and the prestalk- / prespore-DERIVED lineage
# id lists from savill_culmination (stalk lineage = stalk + pathfinder + deposited
# ECM). Measured on COMs only (no tuning, no fabricated numbers).
def _group_mean_z(coms, ids):
    """(T,) mean z of a lineage over samples (nan if the lineage is empty)."""
    coms = np.asarray(coms, float)
    ids = [i for i in ids if 0 <= i < coms.shape[1]]
    if not ids:
        return np.full(coms.shape[0], np.nan)
    return coms[:, ids, 2].mean(axis=1)


def vertical_velocity(coms, steps, ids, *, seconds_per_mcs=SECONDS_PER_MCS):
    """Signed vertical velocity of a lineage: slope of its mean z vs MCS, in
    voxels per 1000 MCS (least-squares over the phase). >0 = net UP, <0 = DOWN.
    nan if the lineage is empty or < 2 samples."""
    z = _group_mean_z(coms, ids)
    st = np.asarray(steps, float)
    m = ~np.isnan(z)
    if m.sum() < 2:
        return float("nan")
    slope = float(np.polyfit(st[m], z[m], 1)[0])    # voxels / MCS
    return slope * 1000.0


def culmination_flow(coms, steps, stalk_ids, spore_ids):
    """Reverse-fountain counter-flow test (the EXPRESSIBLE criterion).

    Returns stalk_vz and spore_vz (signed voxels per 1000 MCS; see
    ``vertical_velocity``), their separation spore_vz - stalk_vz, the endpoint
    mean-z change of each lineage, and ``reverse_fountain`` = (stalk moves DOWN and
    spore moves UP), i.e. stalk_vz < 0 < spore_vz."""
    svz = vertical_velocity(coms, steps, stalk_ids)
    pvz = vertical_velocity(coms, steps, spore_ids)
    sz, pz = _group_mean_z(coms, stalk_ids), _group_mean_z(coms, spore_ids)
    return {"stalk_vz": svz, "spore_vz": pvz, "separation": pvz - svz,
            "stalk_dz": float(sz[-1] - sz[0]), "spore_dz": float(pz[-1] - pz[0]),
            "reverse_fountain": bool(svz < 0 < pvz)}


def _xy_width(frame, ids):
    """2 x RMS xy spread (~diameter) of a cell group at one frame."""
    p = np.asarray(frame)[ids][:, :2]
    return float(2.0 * np.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, axis=1) / 2.0)))


def stalk_geometry(coms, stalk_ids, spore_ids, *, substratum_z=2.0, last_frac=0.2):
    """Final-morphology observables, averaged over the last ``last_frac`` samples.

    stalk_length   max - min z of the stalk lineage's COMs (how far it extends).
    stalk_base_z   mean of the lowest stalk-lineage COM z (near 0 = at the ground).
    anchored       stalk_base_z <= ``substratum_z`` (base reaches the substratum).
    head_width/stalk_width  xy diameters (~2 RMS) of spore vs stalk lineages.
    head_stalk_width_ratio  head_width / stalk_width (a spore head on a thin stalk
                   gives a ratio > 1). nan where a lineage is empty."""
    coms = np.asarray(coms, float)
    stalk = [i for i in stalk_ids if i < coms.shape[1]]
    spore = [i for i in spore_ids if i < coms.shape[1]]
    k = max(1, int(len(coms) * last_frac))
    lengths, bases, hw, sw = [], [], [], []
    for f in coms[-k:]:
        if stalk:
            zs = f[stalk][:, 2]
            lengths.append(float(zs.max() - zs.min()))
            bases.append(float(zs.min()))
            sw.append(_xy_width(f, stalk))
        if spore:
            hw.append(_xy_width(f, spore))
    base_z = float(np.mean(bases)) if bases else float("nan")
    head_w = float(np.mean(hw)) if hw else float("nan")
    stalk_w = float(np.mean(sw)) if sw else float("nan")
    return {"stalk_length": float(np.mean(lengths)) if lengths else float("nan"),
            "stalk_base_z": base_z,
            "anchored": bool(base_z <= substratum_z) if bases else False,
            "head_width": head_w, "stalk_width": stalk_w,
            "head_stalk_width_ratio": head_w / stalk_w
            if (stalk_w and stalk_w > 1e-9) else float("nan")}
