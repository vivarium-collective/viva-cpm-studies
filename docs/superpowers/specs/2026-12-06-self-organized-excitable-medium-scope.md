# Scope: self-organized excitable cAMP medium (foundation upgrade)

**Date:** 2026-12-06
**Why:** The study-#2 phototaxis SPIKE (commits `ca5c7a0`, `7c7fe07`) is a diagnosed
architectural NO. The paper's light-steering needs a **self-organized scroll wave whose
frequency rises with local excitability** (focused light speeds the lit/distal side →
the wave curves → the slug turns toward light). The current foundation cannot express
this, and the same gap blocks studies #3 (fruiting) and #4 (culmination), which are also
scroll-wave based. This doc scopes the fix for review **before** any code.

## Root cause (established, with evidence)

`ExcitableField.pacemaker()` (excitable_field.py:111) injects a **periodic external
suprathreshold source** every `period` MCS at a fixed site. Waves are driven by this
fixed clock (1200 MCS), not by autonomously oscillating cells. The re-spike's 0-D sweep
showed the medium's own autonomous period even at maximal excitability is ~1288–1352 MCS
— **longer** than the 1200-MCS pacemaker — so a lit patch gets entrained and cannot
outrun the clock. Measured middle link: distal/proximal cAMP firing-rate ratio = 1.00,
phase lag ≈ 0, in all seeds. No frequency asymmetry ⇒ no steering.

## What is NOT wrong

`camp_kinetics.py` is the **Panfilov-Pertsov piecewise-linear ("Pushchino") medium that
Marée & Hogeweg actually used** — the correct model. It already has both regimes:
`a_relay` (a>0, excitable relay) and `a_osc` (a<0, autonomous oscillator). The recovery
rate `eps(c)` (eps1/eps2/eps3) sets the period. So the physics is in place; the medium
is simply not being *driven* self-consistently, and the period-vs-excitability range has
not been characterized.

## The upgrade (two parts)

1. **Architecture — drive the medium from the cells, not an external clock.**
   Make the reaction parameter `a` a **per-site array keyed by cell type**: autocycling
   cells → `a_osc` (autonomous oscillators = the wave nuclei), responsive cells →
   `a_relay` (excitable relay). Waves self-organize from the oscillating nuclei. The
   light coupling is already per-site (`set_light_a`), so light lowers `a` (and/or raises
   `eps`) on the lit side → higher local frequency. Retire/flag `pacemaker()`.

2. **Kinetics range — confirm a usable excitability→frequency band.**
   Tune `CampParams` (`a_osc`, `eps*`, `k`) so the period-vs-excitability curve is
   **monotonic in the paper-faithful direction (more excitable → shorter period)** over a
   span wide enough that focused light creates a real distal/proximal frequency asymmetry.

## Crux / de-risk: Stage 0 before the rebuild

The rebuild is only worth it if the two-variable kinetics *can* deliver the frequency
range. That is a **cheap 0-D/1-D sweep** (reuse `simulate_0d` / `simulate_1d`), no
architecture change:

- **Q1:** do autonomous oscillators at `a_osc` produce self-organizing waves (that would
  still drive aggregation)?
- **Q2:** is there a monotonic excitability→frequency range (vary `a` toward `a_osc`,
  and/or `eps`) with enough span that a plausible light gain shortens the lit-side period
  **below** the ambient wave period?

If Q2 fails with this model, the upgrade needs a different excitable model (e.g. a
FitzHugh-Nagumo / Martiel-Goldbeter cAMP kinetics) — a much larger change, and we'd
reconsider. Stage 0 decides this for ~a probe's cost.

## Risk to study #1 (the shared foundation)

Study #1's aggregation + its PASS results (wave period 6.0 min = 1200 MCS, both
load-bearing controls) depend on the fixed pacemaker. Self-organized waves will shift the
period and the aggregation dynamics, so **study #1 must be re-graded** under the new
medium; some outcomes may move. Mitigation: keep the pacemaker mode behind a flag
(back-compat), make the self-organized medium **opt-in** until validated, and re-run
study #1 — reporting any changes honestly rather than hiding them. This is a real cost of
touching the shared substrate and must be surfaced, not smoothed over.

## Effort (rough) and recommended path

- **Stage 0** — kinetics crux probe (Q1+Q2). Small. *Gates everything.*
- **Stage 1** — architecture rebuild (per-site `a` from cell type; retire/flag pacemaker;
  self-organized waves). Moderate.
- **Stage 2** — re-tune kinetics to the chosen range; re-spike phototaxis. Uncertain
  (depends on Stage 0).
- **Stage 3** — re-grade study #1 under the new medium; document changes. Moderate.

**Recommendation:** staged, Stage 0 first. Do not start the rebuild until the crux probe
confirms the excitability→frequency range exists. This avoids a large foundation rebuild
that could hit a kinetics wall, and keeps study #1's working substrate untouched until we
know the upgrade pays off.
