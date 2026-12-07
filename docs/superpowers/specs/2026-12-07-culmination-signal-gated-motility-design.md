# Design: wave-driven culmination via signal-gated motility (+ acellular sheath)

**Date:** 2026-12-07
**Investigation:** dictyostelium (viva-cpm-studies)
**Status:** DESIGN — awaiting approval before any build (per brainstorming hard gate)

## Intent / why

Study #3 (maree-fruiting-body-2001) is a robust negative: the reverse-fountain
*kinematics* reproduce, but the periodic cAMP waves are **not load-bearing** —
confirmed on the external pacemaker (8ffbc58), on the self-organized medium
(2f2e2d2), and against a confinement sheath (8891fb0). Across all three, the
**no-oscillation control reproduces the stalk descent**: the stalk goes down by
*passive mechanics* — gravity + surface tension + (where present) confinement —
which operate whether or not the waves fire. The waves can never be load-bearing
while the tissue rearranges on its own.

In real *Dictyostelium* (and in Marée & Hogeweg's model) cell motion is **driven
by the cAMP signal**: cells move in periodic surges locked to the passing waves and
are largely quiescent between them. Our CPM cells move regardless (thermal
fluctuations + surface tension + gravity), so the no-wave control is never inert and
the waves add nothing attributable.

**This design makes cell motility depend on the cAMP wave**, so that no-wave
genuinely means no-motion, and the periodic waves become load-bearing *by
mechanism*. Paired with a proper acellular sheath (resolving the spike's confound),
this is the mechanistic-sufficiency route to a wave-driven reverse fountain.

## Goals

- **G1.** Cell motility is signal-gated: a cell is actively motile (chemotactic +
  membrane-fluctuating) only in a window locked to the passing cAMP wave;
  quiescent (strongly suppressed motility) otherwise.
- **G2.** With signal-gated motility ON and the self-organized waves firing, the
  tissue moves in periodic surges; with the oscillator OFF (no waves), the tissue is
  **effectively static** (no stalk descent, no spore lift).
- **G3.** An **acellular** confining sheath (ECM that confines without converting /
  consuming cells — fixing the 8891fb0 confound) so wave-driven surges build pressure.
- **G4.** On this foundation, the gravity/no-oscillation **crux flips**: the
  waves arm produces a reverse fountain (stalk down / spore up, both seeds) while the
  no-oscillation control does **not** — the acceptance test for "waves load-bearing."

## Non-goals

- A faithful Marée figure-match (we chose mechanistic-sufficiency, not exact
  reconstruction). Ordinal/directional reproduction of the mechanism is the bar.
- Touching studies #1 / #2, or the #5 capstone.
- Re-grading study #1 onto the self-organized medium (separate, optional).

## Anti-goals (what would make this a failure even if it "works")

- **Making the control inert by fiat.** The signal-gating must be a genuine motility
  mechanism (a cell's activity depends on the local cAMP state), NOT a special-case
  that zeroes the no-wave arm. If the only way the crux flips is a hack that singles
  out the control, that is a failure, not a pass.
- **Forcing the fountain by tuning.** No un-provided term added to manufacture
  stalk-descent; the descent must emerge from signal-gated chemotactic surges under
  confinement. An honest negative (signal-gating still doesn't make waves
  load-bearing) is a valid outcome.
- **Breaking aggregation.** Signal-gated motility must not silently regress study #1.

## Constraints

- Build on the **self-organized medium** (`self_organized=True`, with the
  double-diffusion fix 20b10cb). Keep the pacemaker / study-#1 default
  **byte-identical** — signal-gated motility is **opt-in** (a flag), off by default.
- Investigation branch carries the content/study; a genuinely reusable mechanism
  (signal-gated motility) can later ship as a feature PR to main. No AI attribution.
- Reduced scale as in study #1/#3 (nz≈44, ~64 cells). COM-relative metrics (the
  self-organized mound nucleates off-center).

## Approaches considered

1. **Signal-gated motility (CHOSEN).** Make the cell-motility amplitude depend on the
   local cAMP wave: cells active only in a post-wave window, quiescent otherwise.
   Attacks the root cause (passive mechanics mask the waves). Most faithful. Chosen
   by the user 2026-12-07.
2. **Acellular sheath only, clean re-spike.** Resolve the 8891fb0 confound and re-test
   confinement alone. Rejected as the *primary* lever: the spike already showed the
   descent is wave-independent, so confinement without signal-gating would still leave
   a non-inert control. (Kept as a *secondary* component — G3.)
3. **Full model, all levers at once.** Build sheath + stronger chemotaxis + gating
   together. Rejected for now: harder to attribute which lever did the work; we gate
   on the root-cause lever first and add confinement as needed.

## The decided mechanism design

### M1 — Signal-gated motility (the core new mechanism)
In the CPM, cell motion arises from Metropolis copy-attempts driven by the effective
temperature `T` (membrane fluctuation) plus the chemotaxis bias ΔH_chemo. Today
`wavefront_chemotaxis` gates the *chemotaxis bias* on the wavefront (`c>c_th ∧
v<r_th`), but the *fluctuation motility* (`T`, surface tension) is ungated, so cells
rearrange without the signal.

Make the **per-cell effective motility** signal-gated:
- A cell is **active** when the local cAMP state marks the wavefront (reuse the
  existing gate: mean/sampled `c>c_th ∧ v<r_th` over the cell's sites), else **quiescent**.
- **Active** cells use the normal `T` (and the existing wavefront chemotaxis).
- **Quiescent** cells use a strongly reduced effective `T` (near-frozen membrane) so
  they hold shape/position between waves. (Volume/connectivity constraints still apply.)
- Builder's choice of the cleanest implementation seam: a per-site/per-cell `T`
  multiplier the engine already supports, or gating acceptance of fluctuation copy
  attempts for quiescent cells. Prefer the least invasive seam that the viva-cpm
  `World` exposes; if none exists, the chemotaxis listener is the fallback point.

**Faithfulness check (anti-goal guard):** gating is a function of the local cAMP
state only — identical rule for every cell, in both arms. In the no-oscillation arm
there is simply never a wavefront, so every cell is always quiescent → static tissue.
That is the mechanism doing its job, not a control-specific hack.

### M2 — Acellular confining sheath
A confining boundary that does **not** consume cells (the 8891fb0 confound):
- Represent the sheath as ECM **occupying medium sites** around the aggregate (a
  secreted matrix layer), not by converting prespore/prestalk cells into ECM.
- It is immobile + strongly adhesive to cells (cells don't pass through) but leaves an
  **apical opening** for the stalk. Pre-placed at culmination onset is acceptable
  (secretion dynamics are a later refinement); the key is it confines without removing
  cells from the climbing pool.
- Must coexist with the single-continuous-world constraint the self-organized
  oscillator needs (no `seed_from_labels` rebuild that zeroes the field — see 8891fb0
  notes). Builder reuses the "freeze outer shell in the continuous world" seam but
  targets **medium sites / a matrix layer**, not climbing cells.

### M3 — The acceptance test (new follow-up study)
Study #3 stays concluded-negative. Create a new study
`culmination-signal-gated` (title: "Culmination via signal-gated motility") with the
**pre-registered acceptance criterion** = the crux flip (G4):
- gravity sweep × {waves ON vs no-oscillation} × ≥2 seeds, signal-gated motility ON,
  acellular sheath ON, self-organized medium.
- PASS (waves load-bearing) iff at some g the waves arm reverse-fountains (stalk
  down / spore up, both seeds) AND the no-oscillation control does not (both seeds),
  with the no-oscillation tissue near-static (G2).
- Controls to report: signal-gating ON vs OFF (does gating change the picture?);
  sheath ON vs OFF; the no-oscillation static check.
- Honest negative is a valid outcome (anti-goals).

## What's left to the builder

- The exact viva-cpm seam for per-cell effective `T` / fluctuation gating (M1) —
  survey `World` first; fall back to the chemotaxis-listener point if no `T` seam.
- The quiescent-`T` value and the active window length — calibrate so aggregation
  (study #1 shape) still works with gating ON before running culmination (a gating-on
  aggregation sanity run is a prerequisite step).
- Sheath thickness / apical-opening size (M2) — minimal that confines.
- Study YAML authoring + loop bootstrap for `culmination-signal-gated` (M3).

## Staging (for the plan)
1. M1 signal-gated motility behind a flag; verify pacemaker/study-#1 byte-identical;
   verify gating-ON aggregation still forms a mound (prerequisite).
2. M2 acellular sheath (medium-site matrix, apical opening, no cell consumption).
3. M3 new study + the crux flip test; grade; conclude honestly (pass or negative).
