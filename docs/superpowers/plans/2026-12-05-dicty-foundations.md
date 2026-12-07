# Dictyostelium Foundations — excitable cAMP + wavefront chemotaxis + kinematics — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the shared, independently-testable capability layer every *Dictyostelium* study needs — a reused-kinetics **excitable cAMP medium** coupled to the native `viva-cpm` field, **wavefront-gated chemotaxis**, and a **slug/aggregate kinematics** metrics module — plus acquire the four papers and extract their numeric bands.

**Architecture:** Stay native on `viva-cpm`. The excitable medium = `viva-cpm`'s existing Rust diffusion+decay + a **local vectorised reaction** applied each MCS through the existing Python API (`field_conc` → numpy reaction with a per-site refractory array → `field_add_source_at`). Motility is gated to the rising cAMP front by switching cells between a responsive and a refractory type (`set_cell_type`), driven by the engine's existing `AdaptiveReceptorSubcell` fold-change response. No `viva-cpm` engine change is required for this layer.

**Tech Stack:** Python 3.12, `viva-cpm` (Rust CPM via pyo3, pinned), numpy, process-bigraph, pytest. Kinetics provenance: the two-variable excitable reduction used by Savill & Hogeweg / Marée (Martiel–Goldbeter on BioModels as an optional SBML cross-check via `viva-tellurium`).

**Spec:** `docs/superpowers/specs/2026-12-05-dictyostelium-morphogenesis-design.md`

## Global Constraints

- Python **3.12**; package is **`viva_cpm_studies`**; new code under `viva_cpm_studies/dicty/`.
- **No `viva-cpm` engine change in this plan.** Use only the exposed API: `step`, `advance_fields`, `add_field`, `set_field_dynamics`, `set_secretion`, `set_cell_secretion_scale`, `set_chemotaxis`/`set_chemotaxis_occupancy`, `field_conc`, `field_value_at`, `field_mean_at_cell`, `field_add_source_at`, `cell_coms`, `cell_types`, `set_cell_type`, `cell_lengths`, `set_length_constraint`, `set_external_potential`, `snapshot`, `dims`. If a batched field-set or per-cell chemotaxis-scale is later needed for 3D, it is a **separate `viva-cpm` PR + re-pin**, out of scope here.
- **No fabricated numbers.** Every numeric band/parameter in a test comes from `workspace/references/dicty-cAMP-kinetics.md` (produced by Task 1) with a figure/table/equation citation. Until Task 1 lands, later tasks' assertions reference that file by symbol, not a made-up literal.
- **No AI attribution** in commits (per global rule). All commits in the worktree `~/code/viva-cpm-studies--dictyostelium` on branch `investigation/dictyostelium`; verify `git branch --show-current` and HEAD before each commit.
- Workspace lint must pass (`viva-workspace lint` / the repo's lint target) before each commit that touches `workspace.yaml`.
- **Engine-pin check (do first):** the API above was confirmed on `viva-cpm` `main`; the workspace currently pins `viva-cpm==0.1.3`, which is behind `main`. Before Task 2, verify the pinned wheel actually exposes every method in the API list (esp. `field_add_source_at`, `field_mean_at_cell`, `cell_coms`, `set_cell_type`). If any is missing, bump the per-study `simulator` pin to the earliest `viva-cpm` version/commit that exposes them, record it in the bands file, and keep it a registry/PyPI pin where possible (no Rust rebuild in studies CI).

## Review Focus

- **Operator-splitting stability:** a diffusion `dt·d·2·ndim ≥ 1` or a reaction step larger than the excitable timescale makes the wave blow up / go NaN rather than propagate. → Task 3 stability test.
- **Domain-boundary wave behaviour:** the excitable wave must do the configured thing at edges (absorb vs wrap) — a wave that silently reflects corrupts aggregation geometry. → Task 3 boundary test.
- **Refractory array is lattice-indexed, not cell-indexed:** cells move and divide every MCS; a refractory buffer keyed to cell ids (not sites) desyncs and produces phantom refractoriness. → Task 3 cell-motion test.
- **Degenerate trajectories:** a single cell, zero displacement, or a one-frame series must yield `0.0` speed/turn, never NaN or a divide-by-zero. → Task 5 edge test.
- **Adaptation knockout is the control:** `epsilon = 0` (pure Hill, no fold-change) must abolish net streaming — if it still streams, the wavefront gating is not actually doing the work. → Task 4 knockout test.

---

### Task 1: Acquire the four papers and extract the cAMP kinetics bands

**Files:**
- Create: `workspace/references/papers/savill-hogeweg-1997.pdf`, `maree-phototaxis-1999.pdf`, `maree-fruiting-body-2001.pdf`, `maree-culmination-2002.pdf`
- Create: `workspace/references/dicty-cAMP-kinetics.md`
- Modify: `workspace/references/papers.bib` (4 entries), `workspace.yaml` (`references_pdfs`: 4 bib_key/path/sha256)
- Test: `tests/dicty/test_references_present.py`

**Interfaces:**
- Produces: `workspace/references/dicty-cAMP-kinetics.md` — a committed table of the excitable-medium **equations**, **parameter values**, and published **wave numbers** (wave period, propagation speed, refractory period, chemotaxis form/strength, diffusion constant) each with a `(paper, figure/table/eq)` citation. Every later task reads its literals from here.

- [ ] **Step 1: Write the failing test** — `test_four_pdfs_present_with_sha`, `test_kinetics_doc_has_required_fields`.

```python
REQUIRED_KEYS = {"camp_diffusion_D", "wave_speed", "wave_period",
                 "refractory_period", "excitable_eqns", "chemotaxis_form"}
def test_four_pdfs_present_with_sha():
    for key in ("savill1997","maree1999","maree2001","maree2002"):
        entry = refs_pdfs_by_key()[key]           # from workspace.yaml
        p = WS / entry["path"]
        assert p.exists() and sha256(p) == entry["sha256"]
def test_kinetics_doc_has_required_fields():
    doc = (WS / "workspace/references/dicty-cAMP-kinetics.md").read_text()
    for k in REQUIRED_KEYS:
        assert k in doc, f"missing {k}"
```

- [ ] **Step 2: Run to verify it fails** — `pytest tests/dicty/test_references_present.py -v` → FAIL (files absent).
- [ ] **Step 3: Acquire the PDFs and fill the kinetics doc.** Fetch via the DOIs in the spec §1; **if a paper is paywalled, request the PDF from the user** rather than inventing content. Read each paper's cAMP/model section and transcribe the equations, parameters and reported wave numbers into `dicty-cAMP-kinetics.md` with citations. Add `papers.bib` entries and `workspace.yaml` `references_pdfs` rows (path + sha256).
- [ ] **Step 4: Run to verify it passes** — same command → PASS.
- [ ] **Step 5: Commit** — `git add workspace/references tests/dicty/test_references_present.py workspace.yaml && git commit -m "feat(dicty): add papers + extracted cAMP kinetics bands"`.

---

### Task 2: cAMP excitable-kinetics oracle (0D/1D, reused + validated)

**Files:**
- Create: `viva_cpm_studies/dicty/camp_kinetics.py`
- Test: `tests/dicty/test_camp_kinetics.py`

**Interfaces:**
- Produces:
  - `excite_step(u: np.ndarray, v: np.ndarray, *, params: CampParams, dt: float) -> tuple[np.ndarray, np.ndarray]` — one reaction step of the two-variable excitable system (`u`=cAMP activator, `v`=refractory), **local, vectorised, no spatial term**.
  - `CampParams` dataclass (fields from the Task 1 doc).
  - `simulate_0d(stimulus, *, params, dt, steps) -> np.ndarray` and `simulate_1d(init, *, params, D, dx, dt, steps) -> np.ndarray` (1D = reaction + explicit diffusion, oracle only).

- [ ] **Step 1: Write the failing tests**

```python
def test_subthreshold_decays():          # small stimulus → no spike
    u = simulate_0d(stimulus=P.sub_thresh, params=P, dt=P.dt, steps=P.n)
    assert u.max() < P.spike_floor
def test_suprathreshold_single_spike_then_refractory():
    u = simulate_0d(stimulus=P.supra_thresh, params=P, dt=P.dt, steps=P.n)
    assert count_peaks(u) == 1
    assert refractory_len(u) == approx(P.refractory_period, rel=P.band)   # band from Task 1 doc
def test_1d_traveling_wave_speed():
    frames = simulate_1d(point_init(), params=P, D=P.D, dx=P.dx, dt=P.dt, steps=P.n)
    assert measure_front_speed(frames, P.dx, P.dt) == approx(P.wave_speed, rel=P.band)
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/dicty/test_camp_kinetics.py -v` → FAIL (module absent).
- [ ] **Step 3: Implement `camp_kinetics.py`.** Two-variable excitable reduction per the Task 1 doc (FitzHugh–Nagumo-type: `du/dt = f(u) - v + I`, `dv/dt = eps(u - gamma v)`, exact `f`, `eps`, `gamma`, thresholds from the doc). `simulate_1d` adds an explicit Laplacian for oracle validation only. (Optional provenance: cross-check period against the Martiel–Goldbeter SBML via `viva-tellurium` — note in a docstring, not a test dependency.)
- [ ] **Step 4: Run to verify they pass** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(dicty): excitable cAMP kinetics + 1D wave oracle"`.

---

### Task 3: Light excitable-medium coupling onto the `viva-cpm` field

**Files:**
- Create: `viva_cpm_studies/dicty/excitable_field.py`
- Test: `tests/dicty/test_excitable_field.py`

**Interfaces:**
- Consumes: `excite_step`, `CampParams` (Task 2).
- Produces:
  - `ExcitableField(world, field_idx, params, dt, substeps)` with `v: np.ndarray` (refractory, **lattice-indexed**, length = `prod(world.dims())`).
  - `step(self) -> None` — one MCS of the medium: `world.advance_fields(1)` (diffusion+decay+secretion in Rust) → read `u = world.field_conc(field_idx)` → `u2, self.v = excite_step(u, self.v, params, dt)` → write the delta back site-by-site via `world.field_add_source_at(...)` (or the fewest writes covering changed sites).
  - `pacemaker(self, site, period)` helper for a periodic suprathreshold source.

- [ ] **Step 1: Write the failing tests**

```python
def test_point_stimulus_propagates_outward():
    w = small_world(dims=(80,80,1)); ef = ExcitableField(w, f, P, P.dt, P.sub)
    ef.stimulate_site(center); [ef.step() for _ in range(P.n)]
    assert wave_radius_increases(record_u(ef))
def test_lattice_wave_speed_matches_oracle():
    assert measure_front_speed_on_lattice(...) == approx(P.wave_speed, rel=P.band)
def test_counterpropagating_waves_annihilate():      # refractory tail
    assert n_waves_after_collision(...) == 0
def test_stability_rejects_unstable_dt():             # Review Focus: splitting stability
    with pytest.raises(ValueError):
        ExcitableField(w, f, P, dt=unstable_dt, substeps=1)
def test_refractory_tracks_sites_not_cells():         # Review Focus: lattice-indexed
    # move/divide a cell, assert v stays aligned to sites (no phantom refractoriness)
def test_boundary_behavior_matches_config():          # Review Focus: edges absorb/wrap
    ...
```

- [ ] **Step 2: Run to verify they fail** → FAIL (module absent).
- [ ] **Step 3: Implement `excitable_field.py`.** `v` indexed by site (`x + y*nx + z*nx*ny`), never by cell id. Constructor asserts the explicit-Euler stability bound `dt*D*2*ndim < 1` (raise `ValueError` otherwise). Write-back loops only over sites whose increment is non-negligible to cut the 3D cost. **Perf note (not a blocker here):** the per-site write loop is the known 3D bottleneck; the contingency (batched field-set engine hook or External coupling) is out of scope per Global Constraints.
- [ ] **Step 4: Run to verify they pass** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(dicty): light excitable-medium coupling on viva-cpm field"`.

---

### Task 4: Wavefront-gated chemotaxis (the streaming mechanism)

**Files:**
- Create: `viva_cpm_studies/dicty/wavefront_chemotaxis.py`
- Test: `tests/dicty/test_wavefront_chemotaxis.py`

**Interfaces:**
- Consumes: `ExcitableField` (Task 3); engine `set_chemotaxis`, `set_cell_type`, `cell_coms`, `field_mean_at_cell`; `AdaptiveReceptorSubcell` (fold-change response `r = max(0, θ − m)`).
- Produces:
  - `WavefrontChemotaxis(world, field_idx, *, responsive_type, refractory_type, lambda_chemo, receptor_cfg)`.
  - `step(self) -> None` — per cell: update adaptive `m`; if response `r ≥ activate_occupancy` set cell to `responsive_type` (chemotaxis lambda active), else `refractory_type` (lambda 0); then the medium + CPM advance.
  - `run(self, mcs) -> list` of per-MCS aggregate centroids.

- [ ] **Step 1: Write the failing tests**

```python
def test_cells_stream_toward_pacemaker():
    traj = WavefrontChemotaxis(...).run(P.n)      # pacemaker at one edge
    assert net_displacement_toward(traj, pacemaker_dir) > P.min_stream
def test_adaptation_knockout_abolishes_streaming():   # Review Focus: epsilon=0 control
    traj = WavefrontChemotaxis(..., receptor_cfg={**cfg, "epsilon": 0.0}).run(P.n)
    assert abs(net_displacement_toward(traj, pacemaker_dir)) < P.min_stream
def test_no_wave_no_motion():
    assert net_displacement(no_pacemaker_run()) < P.min_stream
```

- [ ] **Step 2: Run to verify they fail** → FAIL.
- [ ] **Step 3: Implement `wavefront_chemotaxis.py`** using the type-switch gating (responsive↔refractory via `set_cell_type`); `responsive_type` carries `set_chemotaxis` lambda, `refractory_type` carries 0.
- [ ] **Step 4: Run to verify they pass** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(dicty): wavefront-gated chemotactic streaming"`.

---

### Task 5: Slug/aggregate kinematics metrics

**Files:**
- Create: `viva_cpm_studies/dicty/trajectory_metrics.py`
- Test: `tests/dicty/test_trajectory_metrics.py`

**Interfaces:**
- Produces, over a list of `cell_coms()` snapshots (or label snapshots):
  - `aggregate_centroid(coms) -> (x,y,z)`; `migration_speed(centroids, dt) -> float`;
  - `orientation(labels, cell_id|mask) -> float` (principal-axis angle); `elongation(labels, mask) -> float` (major/minor axis ratio);
  - `turning_angle(centroids) -> float` (net heading change);
  - `elongation_rate(elongations, dt) -> float`.

- [ ] **Step 1: Write the failing tests** — synthetic trajectories with known answers.

```python
def test_migration_speed_constant_velocity():
    assert migration_speed(line_centroids(v=2.0, dt=1.0), dt=1.0) == approx(2.0)
def test_turning_angle_right_angle_turn():
    assert turning_angle(right_angle_path()) == approx(90.0, abs=1.0)
def test_elongation_of_known_ellipse():
    assert elongation(ellipse_labels(a=10,b=5), mask) == approx(2.0, rel=0.1)
def test_degenerate_single_frame_is_zero_not_nan():   # Review Focus: degenerate
    assert migration_speed([(0,0,0)], dt=1.0) == 0.0
    assert turning_angle([(0,0,0)]) == 0.0
```

- [ ] **Step 2: Run to verify they fail** → FAIL.
- [ ] **Step 3: Implement `trajectory_metrics.py`** (centroid from coms; orientation/elongation from the per-cell pixel second-moment / inertia tensor of `snapshot()` labels; guard empty/one-frame → `0.0`).
- [ ] **Step 4: Run to verify they pass** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(dicty): slug/aggregate kinematics metrics"`.

---

### Task 6: Register the `dicty` subpackage + end-to-end smoke composite

**Files:**
- Create: `viva_cpm_studies/dicty/__init__.py`, `workspace/composites/dicty_streaming_smoke.py` (or the workspace's composite convention)
- Modify: whatever registers workspace processes/composites (`build_core`) to include `viva_cpm_studies.dicty`
- Test: `tests/dicty/test_streaming_smoke.py`

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces: a small 2D composite — pacemaker cAMP wave + a patch of chemotactic cells — that runs N MCS and emits an aggregate-centroid trajectory + a streaming metric. This is the template the five study composites extend.

- [ ] **Step 1: Write the failing test**

```python
def test_streaming_smoke_composite_runs_and_streams():
    out = run_composite("dicty_streaming_smoke", mcs=P.smoke_mcs)
    assert out["streaming_metric"] > P.min_stream
    assert len(out["centroid_trajectory"]) == P.smoke_mcs
```

- [ ] **Step 2: Run to verify it fails** → FAIL.
- [ ] **Step 3: Implement the composite + registration.** Real `viva_cpm_studies.composites.*` wiring (no mock), reusing Tasks 3–5.
- [ ] **Step 4: Run to verify it passes** → PASS; also run the full `tests/dicty/` suite and `viva-workspace lint`.
- [ ] **Step 5: Commit** — `git commit -m "feat(dicty): register dicty subpackage + streaming smoke composite"`.

---

## Downstream plans (staged — written after Task 1 delivers each paper's bands)

These are **separate plans**, each its own working/testable deliverable, built via the viva model-building loop (`/model-build` → `/tests` → `/model` → gate → findings/report) on top of this Foundations layer. Each is written only once Task 1 has put that paper's figure/table bands in `dicty-cAMP-kinetics.md` + a per-study bands file, so its tests carry real numbers.

1. **`savill-hogeweg-1997`** — 3D streaming→aggregation→mound→sorting→slug; figure-match gates (slug speed, sorting fraction, aspect ratio). Heaviest; mini + Ray.
2. **`maree-phototaxis-1999`** — slug turning angle vs light (light → `set_external_potential`/ammonia-modulated wave speed); figure-match turning-angle band.
3. **`maree-fruiting-body-2001`** — culmination; stalk length / spore-head position via length + chemotactic pressure.
4. **`maree-culmination-2002`** — detailed culmination mechanics; stalk elongation rate, anchoring, final proportions.
5. **`full-cycle-integration`** — **bounded qualitative** 3D capstone: one parameter set, the ordered sequence emerges (single aggregate → motile slug → stalk+spore-head), checked structurally; reproduces S&H 1997's unified-model claim. Grouped with 1–4 under investigation `dictyostelium` via `/investigate`.
