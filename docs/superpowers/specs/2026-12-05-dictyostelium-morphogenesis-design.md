# Design — *Dictyostelium* morphogenesis: a CPM investigation reproducing the Hogeweg-lineage life-cycle models, then integrating them

**Date:** 2026-12-05
**Workspace:** `viva-cpm-studies` (branch `investigation/dictyostelium`)
**Status:** draft for approval

---

## 1. Intent and why

Reproduce, at **quantitative figure-match fidelity**, the four classic Cellular Potts
Model (CPM) papers that model successive stages of the *Dictyostelium discoideum*
life cycle, then **integrate them into a single simulation** — one model, one
parameter set — in which the whole developmental sequence (aggregation → mound →
slug → culmination → fruiting body) **emerges** from cell behaviour and cell–cell
interaction, rather than being staged by hand.

The four papers:

| # | Study slug | Paper | Stage reproduced |
|---|------------|-------|------------------|
| 1 | `savill-hogeweg-1997` | Savill & Hogeweg 1997, *J. Theor. Biol.* 184(3):229–235 | 3D streaming, aggregation, mound, cell sorting, slug migration |
| 2 | `maree-phototaxis-1999` | Marée, Panfilov & Hogeweg 1999, *Proc. R. Soc. B* 266:1351–1360 | Slug phototaxis (collective light orientation) |
| 3 | `maree-fruiting-body-2001` | Marée & Hogeweg 2001, *PNAS* 98(7):3879–3883 | Fruiting-body formation (culmination) |
| 4 | `maree-culmination-2002` | Marée & Hogeweg 2002, *Bull. Math. Biol.* 64(2):327–353 | Detailed culmination mechanics |
| 5 | `full-cycle-integration` | — (reproduces the *unified-model* claim of #1) | One parameter set, whole cycle, 3D |

**Why this is coherent, not five unrelated models:** these papers are one research
lineage that extends the *same* Glazier–Graner formalism to ever-more-complex
morphogenesis without re-parameterising between stages. Savill & Hogeweg 1997
explicitly claim a single model runs the whole early sequence; the Marée papers add
differentiation, cAMP signalling and mechanics to carry it through culmination.
**So the integration capstone (#5) is these papers' own central scientific claim,
not an engineering bolt-on.** It is the headline deliverable.

**Why now:** the workspace already contains the building blocks — `glazier-graner-1993`
(differential adhesion), `chemotactic-recruitment` (secretion + gradient chemotaxis),
and `influenza-sego2022` (CPM + multiple diffusible fields + per-cell differentiation
+ coupling to an external dynamical compartment, at figure-match fidelity). The only
genuinely missing engine capability is the **excitable cAMP medium**.

## 2. Goals / non-goals / anti-goals

**Goals**
- Five studies under one investigation `dictyostelium`, each with **pre-registered
  numeric gates** tied to specific figures/tables and **remade figures**, matching the
  rigor bar held for `glazier-graner-1993` and `influenza-sego2022`.
- A reusable **excitable-medium capability** for `viva-cpm` fields (cAMP relay with a
  refractory variable), built from reused/citable kinetics.
- A **3D integrated run** (#5) that produces the full morphogenetic sequence under a
  single parameter set, reproducing Savill & Hogeweg 1997's unified-model claim.

**Non-goals**
- No new general-purpose multiscale framework; we compose existing `viva-` pieces.
- Not switching the CPM engine to `viva-compucell3d` (explicitly rejected — stay native
  on `viva-cpm`).
- Not reproducing every supplementary panel of the 2002 paper; target its *primary*
  culmination figures/tables.

**Anti-goals (would make this a failure even if it "runs")**
- Hand-staging the life cycle (scripting stage transitions) instead of letting them
  emerge — defeats the entire point of #5.
- A phenomenological cAMP field (diffusion+decay only) dressed up as excitable — the
  relay/streaming/phototaxis mechanisms require a genuine excitable medium.
- Figure "match" asserted by eye without a pre-registered band and a cited source
  number.

## 3. Constraints

- **Fidelity bar: quantitative figure-match** (user decision). Each study pre-registers
  bands extracted from the paper's own figures/tables and grades a run against them.
- **Stay native on `viva-cpm`** (user decision) — the Rust CPM engine owns cells,
  adhesion, volume/length/membrane constraints, mitosis, chemotaxis energy, and the
  diffusible-field grid.
- **cAMP build = Light-then-External** (user decision): start with the Light coupling;
  promote only the runs that need it to the External coupling.
- **#5 capstone pass bar = qualitative emergence, bounded** (user decision): #5 passes
  when the ordered sequence (aggregation→mound→slug→culmination→fruiting body) emerges
  under one unchanged parameter set, with structural/behavioural checks — it is *not*
  gated on numeric figure-match (that stays the job of #1–#4). This reproduces Savill &
  Hogeweg 1997's own (largely qualitative) unified-model claim and keeps the 3D budget
  bounded.
- **Compute venue / replication (builder-check call):** 2D studies (#2–#4) and all
  prototyping on the laptop at the workspace's seed norm (~5 seeds); heavy 3D runs (#1,
  #5) on the **Mac mini via Ray sweeps**, with seed counts reduced and **explicitly
  power-noted** (documented, not silently under-powered). See memory
  `feedback_mini_ray_parallel_sweeps`.
- **Worktree discipline:** all commits in `~/code/viva-cpm-studies--dictyostelium`,
  never the shared checkout; verify branch/HEAD before each commit/push.
- **Inputs not yet in the workspace:** the four paper PDFs are *not* in
  `workspace/references/` yet. Figure-match requires them. Acquiring the four PDFs (DOIs
  supplied by the user) into `workspace/references/papers/` with `papers.bib` entries
  and sha256 is a **prerequisite** of the build and the first task in the plan.

## 4. Engine capability audit (what exists vs. the one gap)

Confirmed present in `viva-cpm` (Rust core) and the workspace:
- 3D lattice (`dims: [usize; 3]`, per-axis boundary) — 2D is z-dim = 1.
- Differential adhesion (contact matrix), volume/length/membrane/junction constraints,
  connectivity, **mitosis** (cell division).
- Diffusible **fields**: forward-Euler **diffusion + linear decay + per-type secretion
  + per-cell secretion scale**; **Hill-saturated chemotaxis** energy (`set_chemotaxis`,
  `chemo_theta`); per-site getters (`field_conc`, `field_value_at`) and `add_source_at`
  (signed) writers.
- **Subcellular-process seam** (`viva_cpm/coupling.py`): one process per cell, reading
  `field_at_cell` and writing per-cell state maps (`fates`, `adaptation`). This is how
  **chemotactic adaptation** (Marée) and **prestalk/prespore differentiation** are
  expressed — *not* engine gaps.
- Structural metrics (`viva_cpm/metrics.py`): heterotypic boundary, connected
  components, radial counts/thickness, central axis, lumen depth.

**Two capability points confirmed by source audit (builder-check resolutions).**
- *Wavefront (temporal) sensing is bounded, not a second gap.* The chemotaxis energy is
  level/instantaneous-gradient based (`set_chemotaxis` lambda per type, optional Hill
  occupancy), but the engine already ships `AdaptiveReceptorSubcell` doing fold-change
  adaptation (`response = max(0, θ − m)`, slow setpoint `dm/dt = ε(θ − m)`) — the Dicty
  adaptation substrate. Gating motility to the rising cAMP front is then either a small
  **per-cell chemotaxis-scale hook** (mirrors the existing per-cell *secretion*-scale
  hook) or **type-switching via the fate seam**. Recorded as a bounded engine task, not
  an open motility rewrite.
- *Trajectory metrics must be built.* `metrics.py` is per-frame/structural only; the #1,
  #2, #4 headline gates (slug speed, turning angle, elongation rate) need
  centroid/velocity/orientation-over-time. A small **trajectory-metrics module** is in
  scope as a study readout.

**The one genuine gap — the excitable cAMP medium.** The field core does *linear*
diffusion+decay only. The Hogeweg-lineage models drive streaming, slug motion and
phototaxis with cAMP as an **excitable medium**: a two-variable (activator +
refractory) FitzHugh–Nagumo-type system that produces relayed, self-regenerating
waves with a refractory period. Chemotaxis responds only to the **wavefront** (the
rising cAMP gradient), which is what organises streaming and coordinated motion.

**Key decomposition (the reuse insight).** An excitable medium = **diffusion**
(spatial stencil) + **reaction** (local kinetics):
- Diffusion is spatial → **stays in `viva-cpm`'s Rust core**, co-located with the cells
  (fast; correct lattice alignment).
- Reaction is **purely local per-site** → embarrassingly parallel → a **vectorised
  array update**, cheap even in Python. The reaction has *no stencil*, so it does not
  need a spatial PDE engine and does not threaten 3D performance.

## 5. Approaches considered (for the cAMP build)

The fidelity bar (figure-match) and engine (native `viva-cpm`) are fixed by the user;
the live architectural choice was **how to add the excitable medium**. Earlier options
A (hand-written Rust reaction term), B (bespoke Python stepper), C (hybrid) were
superseded once we surveyed the ecosystem for reuse. The final set:

- **Light coupling (chosen first).** `viva-cpm` keeps doing diffusion+decay+secretion;
  a **reaction step** applies the excitable kinetics *locally, vectorised* each MCS and
  writes the signed increment into the field (via `add_source_at` / a small field-set
  hook). The refractory variable lives in a composite store. The kinetics are **reused
  and citable** — the two-variable excitable cAMP model; the fuller **Martiel–Goldbeter**
  kinetics is on **BioModels as SBML**, loadable/validatable through **viva-tellurium**
  or **viva-simbio** as an oracle. Minimal/no Rust change; fast.
- **External coupling (promote as needed).** Hand the cAMP field entirely to a reused
  reaction-diffusion engine — **viva-fipy** (general reaction-advection-diffusion,
  **structured grid = exact CPM-lattice match**; ideal for the 2D Marée studies and
  prototyping) or **viva-vcell-fvsolver** (VCell's validated **3D** finite-volume
  reaction-diffusion; ideal for the 3D Savill–Hogeweg run and the integration). Costs a
  per-MCS field-array exchange between engines; buys a gold-standard validated solver.
- **(Rejected) switch to `viva-compucell3d`** — CC3D ships *Dictyostelium* cAMP
  natively (maximum reuse) but abandons the `viva-cpm` Rust spine the workspace's other
  figure-match studies use. User rejected.

**Decision: Light-then-External.** Build and validate on Light (prototyping + the 2D
studies #2–#4), and **promote only the runs that need it** — primarily the 3D
Savill–Hogeweg run (#1) and the integration (#5) — to External (viva-vcell-fvsolver),
*if and only if* the Light path cannot hit the pre-registered bands. The reused SBML
kinetics is the shared, citable core in both.

## 6. The parts decided (how it gets built)

**6.1 Investigation + study structure.** One investigation `dictyostelium` grouping the
five studies of §1 via `/investigate`. Each study #1–#4 is driven through the
model-building loop (`/model-build`): author pre-registered tests from the paper
(`/tests`), wrap/compose the real model (`/model`, `/catalog`), iterate the *model*
(never the locked tests) to the severity gate, then generate findings/verdicts/report
from the run. #5 composes the validated pieces.

**6.2 The excitable-medium capability (Light).** A reusable reaction module:
- kinetics sourced as SBML (Martiel–Goldbeter from BioModels) and/or the two-variable
  excitable reduction the papers use; validated once, in 0D/1D, against the published
  wave behaviour (period, speed, refractory time) — this validation is itself a small
  gated check and the **oracle** for the coupled runs;
- applied per-site, vectorised, each MCS, writing the signed cAMP increment into the
  `viva-cpm` field; refractory variable in a composite store;
- chemotaxis gated to the wavefront (rising-gradient sensing), via the existing
  chemotaxis energy + the subcellular adaptation seam.
Whether this needs a tiny `viva-cpm` field-set hook (vs. `add_source_at` alone) is a
**builder-settleable** implementation detail; if a Rust change is needed it lands as a
small, tested `viva-cpm` engine PR (reusable capability), consistent with the
ecosystem reuse norm.

**6.3 Differentiation & mechanics.** Prestalk/prespore differentiation and chemotactic
adaptation via per-cell subcellular processes (the `coupling.py` seam). Culmination
mechanics (stalk elongation under chemotactic pressure, slime-sheath/anchoring,
spore-head rise) expressed with `viva-cpm`'s volume/length/membrane constraints +
the pressure produced by coordinated chemotaxis — matching the Marée mechanism.

**6.4 Integration (#5) is 3D** (user default): Savill & Hogeweg 1997's unified 3D
model is the spine; the 2D Marée culmination detail is adapted into it. The 2D Marée
studies (#2–#4) remain the higher-fidelity *stage references* the 3D integration is
checked against. **#5 is gated on qualitative emergence (bounded)** — the ordered
sequence emerging under one unchanged parameter set, with structural/behavioural checks
(e.g. single-aggregate formation, a motile slug, a stalk+spore-head final body), *not*
on hitting #1–#4's numeric bands. Because the bar is emergence, the earlier
"2D-fallback" escape hatch is no longer load-bearing; 3D culmination mechanics only need
to be qualitatively right. A later numeric hardening of #5 is possible but is an
explicit out-of-scope stretch (see `/harden`).

**6.5 Gates (per study, pre-registered, figure-cited).** Indicative observables to be
pinned to exact bands during the plan once the PDFs are in:
- #1: single-mound aggregation; **slug migration speed**; prestalk tip localisation /
  sorting fraction; slug aspect ratio; streaming morphology.
- #2: **phototaxis turning angle** vs light direction/intensity; reorientation
  trajectories.
- #3: fruiting-body morphology — **stalk length**, spore-head position, stalk-tube
  formation; prestalk/prespore final arrangement.
- #4: **stalk elongation rate/dynamics**, slime-sheath/anchoring behaviour, final body
  proportions.
- #5 (**bounded, qualitative**): the ordered sequence emerges under one unchanged
  parameter set — single-aggregate formation, a motile slug, and a stalk+spore-head
  final body, each checked structurally/behaviourally. Numeric band-matching is **not**
  required for #5 to pass.

**6.6 Reuse ledger (citable dependencies).** `viva-cpm` (CPM core); cAMP kinetics via
SBML/BioModels through `viva-tellurium` or `viva-simbio`; `viva-vcell-fvsolver` /
`viva-fipy` for External promotion. Each pinned per study for reproducibility, as the
workspace requires.

## 7. Left to the builder (plan stage)

- Acquire the four PDFs → `workspace/references/papers/` + `papers.bib` + sha256
  (prerequisite; DOIs supplied).
- Extract exact numeric bands from each paper's figures/tables and pre-register them.
- Decide the excitable kinetics form (full Martiel–Goldbeter vs two-variable reduction)
  per study, from what each paper actually used; pick the SBML source entry.
- Settle whether a `viva-cpm` field-set hook and/or per-cell chemotaxis-scale hook is
  needed, and if so land the (small, tested, reusable) engine PR.
- Build the trajectory-metrics module (centroid/velocity/orientation/elongation).
- Choose which runs get promoted to External, and whether `viva-vcell-fvsolver` or
  `viva-fipy` for each. **Risk:** no per-MCS bidirectional field-exchange seam between
  an external PDE engine and `viva-cpm` exists yet — if External is needed, that seam is
  itself a project. The plan should keep External off the critical path (Light targets
  all bands first) and treat the seam as contingency, not baseline.
- Sequence: PDFs/kinetics-oracle → #1 (early sequence, the richest single model) →
  #2–#4 → #5 integration.
```
