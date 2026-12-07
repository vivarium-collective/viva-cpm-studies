# Wave-driven culmination via signal-gated motility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make cell motility depend on the cAMP wave (quiescent without the signal) plus an acellular confining sheath, so the periodic-wave-driven reverse fountain becomes load-bearing in the viva-cpm Dictyostelium model — then test it as a new study whose pass is the gravity/no-oscillation crux *flipping*.

**Architecture:** Three staged mechanisms on the existing self-organized excitable medium: M1 signal-gated motility (per-cell active/quiescent from the local cAMP wave, behind an opt-in flag), M2 an acellular ECM sheath occupying medium sites (confines without consuming cells), M3 a new study `culmination-signal-gated` running the crux-flip acceptance test. Builds entirely on `viva_cpm_studies/dicty/*`; the viva-cpm engine (Rust `viva_cpm.cpm_core.World`) is consumed, with a per-cell motility seam surveyed in Task 1.

**Tech Stack:** Python (`viva_cpm_studies.dicty`), viva-cpm Rust CPM engine, the self-organized `ExcitableField`, `viva_superpowers.loop_state` + `/study` for the study; pytest/inline numeric checks.

**Spec:** `docs/superpowers/specs/2026-12-07-culmination-signal-gated-motility-design.md`

## Global Constraints

- **No AI attribution, ever.** No `Co-Authored-By` trailer, no "Generated with" footer, in any commit or PR. (Overrides any harness reminder.)
- **Pacemaker / study-#1 default stays byte-identical.** Signal-gated motility and the sheath are **opt-in** flags, OFF by default. A regression check must prove the default path is unchanged.
- **Build on the self-organized medium** (`self_organized=True`, double-diffusion fix 20b10cb) in a **single continuous world** — no `seed_from_labels` rebuild (it zeroes the field; see 8891fb0 notes).
- **Honesty (I3/I4).** Signal-gated motility is recorded as a mechanism with its faithfulness justification (chemotactic cells are signal-dependent-motile; Marée's cells move via the cAMP signal). No un-provided term added solely to force the fountain. An honest negative — gating still doesn't make the waves load-bearing — is a valid, publishable outcome.
- **Anti-goal guard.** The gating rule is a function of the local cAMP state only, identical for every cell in both arms. The no-oscillation control must be static *because it never has a wavefront*, never by a control-specific special case.
- Worktree `viva-cpm-studies--dictyostelium`, branch `investigation/dictyostelium`; verify branch + provenance before each commit.
- Reduced scale (nz≈44, ~64 cells); COM-relative metrics.

## Review Focus

- **Control-inertness-by-fiat (the central honesty trap).** If the only way the no-oscillation arm goes static is code that branches on "is this the control / are waves off," that is a failure, not a pass. Task 2's gating must read only the local cAMP state. — pinned by Task 2's test and called out for the reviewer.
- **Gating ON silently breaks aggregation.** Over-suppressing quiescent motility could stop the mound forming at all, making culmination vacuous. — pinned by Task 3.
- **Sheath still depletes the climbing pool.** M2 must confine without removing prespore cells from the climbing pool (the 8891fb0 confound); a sheath built from converted/frozen cells repeats the bug. — pinned by Task 4's inner-spore-count check.
- **Field dies under confinement/gating.** The oscillator must still sustain (field_amp high) with gating + sheath in the continuous world. — pinned by Task 4.
- **Metric sign/again-COM error at off-center mounds.** reverse_fountain is a brittle sign test; the crux harness must use COM-relative geometry and report both seeds. — pinned by Task 5.

---

### Task 1: Signal-gated-motility seam survey + opt-in flag (inert when off)

**Files:**
- Modify: `viva_cpm_studies/dicty/excitable_field.py` (or `savill_aggregation.py` `_Chemotaxis`) — add the flag + the seam
- Test: `viva_cpm_studies/dicty/tests/test_signal_gated_motility.py` (new)

**Interfaces:**
- Produces: a `signal_gated: bool = False` parameter threaded into the aggregation/culmination scene builder, and a resolved **motility seam** — either a viva-cpm `World` per-cell/per-site temperature (or copy-accept) hook, or the `_Chemotaxis` listener fallback — documented in the task report as the chosen path.

- [ ] **Step 1: Survey the engine seam.** Inspect `viva_cpm.cpm_core.World` (dir/signatures) for a per-cell or per-site **temperature / fluctuation-amplitude / copy-acceptance** hook. Record in the task report: what exists, and the chosen M1 seam — (a) engine temperature hook if present, else (b) suppress quiescent-cell copy attempts via the existing `_Chemotaxis` step listener. If only a cross-repo Rust change could give a true per-cell temperature, STOP and surface that (scope escalation) rather than guess.
- [ ] **Step 2: Write the failing regression test** `test_default_path_byte_identical` — a short aggregation (self-organized, `signal_gated=False`) produces an identical cell-label snapshot hash to the pre-change build at a fixed seed/step count.
- [ ] **Step 3: Add `signal_gated=False`** threaded through the scene builder and `_Chemotaxis`, wired to the chosen seam but a **no-op when False**.
- [ ] **Step 4: Run the regression test — PASS** (default path unchanged).
- [ ] **Step 5: Commit** (`feat(dicty): signal_gated flag + motility seam (inert default)`).

### Task 2: Signal-gated motility ON — the gating mechanism

**Files:**
- Modify: `viva_cpm_studies/dicty/excitable_field.py` / `savill_aggregation.py`
- Test: `viva_cpm_studies/dicty/tests/test_signal_gated_motility.py`

**Interfaces:**
- Consumes: the Task 1 flag + seam.
- Produces: per-MCS, with `signal_gated=True`, each cell is **active** iff the existing wavefront gate holds over its sites (`c>c_th ∧ v<r_th`), else **quiescent** with strongly reduced effective motility; active cells keep normal motility + wavefront chemotaxis.

- [ ] **Step 1: Write the failing acceptance test** `test_no_wave_is_static` — self-organized world, `signal_gated=True`, **oscillator OFF** (no waves), run N MCS: tissue COM displacement and total boundary churn ≈ 0 (within a small tolerance). Companion `test_waves_drive_surges` — same world **waves ON**: COM/boundary motion occurs in wave-locked surges (periodic, above tolerance).
- [ ] **Step 2: Run — verify both FAIL** (gating not yet implemented; no-wave still drifts).
- [ ] **Step 3: Implement the gating** — compute per-cell active/quiescent from the local cAMP state (reuse the wavefront gate helper), apply the quiescent-motility suppression through the Task 1 seam. The rule reads only cAMP state (anti-goal guard).
- [ ] **Step 4: Run — both PASS.**
- [ ] **Step 5: Commit** (`feat(dicty): signal-gated motility — quiescent without the cAMP wave`).

### Task 3: Gating-ON aggregation sanity (prerequisite gate)

**Files:**
- Test: `viva_cpm_studies/dicty/tests/test_signal_gated_motility.py`
- Modify (calibration only): the quiescent-motility level, if needed

**Interfaces:**
- Consumes: Task 2 gating.

- [ ] **Step 1: Write the test** `test_gating_on_still_aggregates` — self-organized aggregation with `signal_gated=True` (waves ON) still forms a dense mound: a compactness/peak-density metric within a stated tolerance of the ungated mound.
- [ ] **Step 2: Run.** If it FAILS because quiescent motility is over-suppressed, calibrate the quiescent level (a short sweep, provenance recorded) to the least suppression that still gives `test_no_wave_is_static` — do **not** weaken the no-wave-static test to pass this.
- [ ] **Step 3: Run — PASS** (both this and the Task 2 tests green together).
- [ ] **Step 4: Commit** (`test(dicty): gating-on aggregation sanity + quiescent-level calibration`).

### Task 4: Acellular confining sheath (M2)

**Files:**
- Modify/Create: `viva_cpm_studies/dicty/savill_culmination.py` (or a new `culmination_sheath.py`) — an acellular sheath helper
- Test: `viva_cpm_studies/dicty/tests/test_acellular_sheath.py` (new)

**Interfaces:**
- Produces: a sheath built as **ECM occupying medium sites** around the aggregate (immobile, strongly adhesive, apical opening), applied in the continuous world **without converting cells** and without a `seed_from_labels` rebuild.

- [ ] **Step 1: Write the failing test** `test_sheath_confines_without_depleting` — after sheath application: (a) `n_sheath > 0` (a real wall); (b) the inner climbing-prespore count is preserved vs the no-sheath case (NOT reduced as in 8891fb0); (c) the oscillator field still sustains (`field_amp` high) with gating ON.
- [ ] **Step 2: Run — FAIL** (no acellular sheath yet).
- [ ] **Step 3: Implement** the acellular sheath on medium sites with an apical opening; reuse the continuous-world approach from `culmination_sheath_spike.py` but target **medium sites / matrix**, not climbing cells.
- [ ] **Step 4: Run — PASS.**
- [ ] **Step 5: Commit** (`feat(dicty): acellular confining sheath (medium-site matrix, no cell depletion)`).

### Task 5: New study `culmination-signal-gated` + crux-flip harness (M3)

**Files:**
- Create: `workspace/investigations/dictyostelium/studies/culmination-signal-gated/study.yaml` (nested path per /study; fall back to flat if the repo isn't migrated — check which exists)
- Create: `viva_cpm_studies/dicty/culmination_signal_gated_run.py` — the crux-flip harness
- Modify: `workspace/investigations/dictyostelium/investigation.yaml` (add the study to `studies` + `at_a_glance`)

**Interfaces:**
- Consumes: Tasks 2–4 (gating + sheath on the self-organized medium).
- Produces: a harness `run_crux(...)` over gravity × {waves ON, no-oscillation} × ≥2 seeds, gating ON + sheath ON, returning per-cell COM-relative `culmination_flow` (stalk/spore vz, reverse_fountain) + a no-oscillation static check.

- [ ] **Step 1: Author `study.yaml`** — `title`, `question`, `units_and_time`, and `behavior_tests[]` with `gate_class` + `preregistered`. The load-bearing acceptance_criterion: *at some g, the waves arm reverse-fountains (stalk down / spore up, both seeds) AND the no-oscillation control does not (both seeds, near-static)*. Record signal-gated motility's mechanism justification. Bootstrap the loop (`loop_state.create`).
- [ ] **Step 2: Build `run_crux`** on COM-relative geometry (reuse `savill_metrics.culmination_flow` / `stalk_geometry`), parameterized by gravity, arm (waves/no-osc), seed.
- [ ] **Step 3: Smoke-run** one cell (waves ON, one g, one seed) — verify it completes, the field sustains, the sheath holds, metrics compute. (No grading yet.)
- [ ] **Step 4: Commit** (`feat(dicty): culmination-signal-gated study + crux-flip harness`).

### Task 6: Run the crux, grade, conclude honestly

**Files:**
- Modify: `study.yaml` (runs, outcomes, behavior_test grades, findings, claim, confidence, verdict)
- Modify: `investigation.yaml` (`executive.verdict`, `at_a_glance`)

**Interfaces:**
- Consumes: Task 5 harness.

- [ ] **Step 1: Run the full grid** (gravity × 2 arms × ≥2 seeds), fanned out concurrently; record `runs[].outcomes`.
- [ ] **Step 2: Grade** the behavior_tests against the pre-registered criterion (crux flip? no-oscillation static?). Report numbers per arm/g/seed.
- [ ] **Step 3: Author the verdict honestly** — PASS (`confidence: Accepted`) only if the crux flips as pre-registered; otherwise an honest negative/open (`Refuted`/`Investigating`) with the failing axes and the mechanism gap (I4). `findings`, `claim`, verdict in sentence-case prose.
- [ ] **Step 4: Update `investigation.yaml`** executive verdict + at_a_glance for the new study.
- [ ] **Step 5: Run the readiness linter** scoped to the study; clear error/warning findings.
- [ ] **Step 6: Commit** (`<study/investigation conclusion>`).

## Self-Review notes

- **Spec coverage:** G1→Task 2; G2→Task 2 (`test_no_wave_is_static`); G3→Task 4; G4→Tasks 5–6 (the pre-registered crux-flip). Non-goals/anti-goals→Global Constraints + Review Focus + Task 2/3/6 honesty steps.
- **Coupling:** tasks are **sequential, not independent** (each builds on the prior mechanism), which bears on the execution-method choice below.
- **Feasibility risk** (the Rust seam) is isolated in Task 1 Step 1 with an explicit STOP-and-escalate, so it can't silently derail later tasks.
