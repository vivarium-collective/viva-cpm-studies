# savill-hogeweg-1997 — pre-registered behavior_tests (DRAFT)

Pre-registration (stated BEFORE the runs land). Fidelity bar = **honest mixed**
(user decision 2026-12-06): ordinal tests for the morphogenetic sequence +
wide quantitative bands for the few numbers the paper/plots support, with every
graph-read value flagged. All `gate_class: acceptance_criterion` (directional
priors). Observables are finalized against the real composite readouts once the
scene is built (`check-observables` before any run); `measure` names below are
the intended observables.

```yaml
units_and_time:
  tick: "1 MCS ≈ 0.3 s (Savill 1997 Fig 1 caption scaling); no independent time calibration"
  quantities:
    length: "grid points; ~2 µm/point derived from '8 µm³/point' (Fig 1 caption), NOT the 5 µm/point the Marée papers use — do not mix"
    cAMP: "dimensionless model units (Panfilov-Winfree excitable PDE)"
    volume: "lattice voxels (target V≈68 in paper; reduced-scale value declared in the composite)"

preregistered:
  declared_before_runs: true
  date: '2026-12-06'

behavior_tests:
  # --- H1 / H5: the headline — morphogenesis in order (ordinal) ---
  - name: developmental_sequence_in_order
    classification: ordinal
    gate_class: acceptance_criterion
    measure: "ordered morphogenetic stages of one run (monolayer → streams → single central mound → mound fall → migrating slug)"
    pass_if: "stages occur in the stated order: radial streams form before a single connected central mound; mound z-extent rises then (after gravity on) the aggregate's centre-of-mass translates laterally (slug crawl)"
    cites: [savill1997]   # Fig 1(a-f), Fig 2, Sec 3-4
    note: "single run in the paper (no variance); order is the hard requirement, time anchors are loose"

  # --- H4: cAMP wave period (quantitative band, wide) ---
  - name: camp_wave_period
    classification: quantitative_band
    gate_class: acceptance_criterion
    measure: "mean cAMP wave period at the aggregation centre (min/wave)"
    pass_if: "mean period in [5.3, 8.9] min  (paper 7.1 min/wave, ±25% — derived from Fig 1 caption '7 waves per 50 min', and the autocycling b is unstated so the period is a modelled, not paper-checkable, value)"
    cites: [savill1997]   # Fig 1 caption; already in dicty_bands.yaml (savill1997_aggregation)

  # --- S1: initial condition (setup check; test the RATIO at reduced scale, not 832) ---
  - name: initial_composition_ratio
    classification: quantitative_band
    gate_class: acceptance_criterion
    measure: "prestalk fraction of non-autocycling cells at t0; presence of a small central autocycling cluster"
    pass_if: "prestalk:prespore ≈ 1:4 (prestalk fraction 0.20 ± 0.04); n_autocycling ≥ 1 at the centre"
    cites: [savill1997]   # Fig 1 caption ('approximately one fifth prestalk')
    note: "absolute cell count is our declared reduced scale, so we test composition, not the paper's 832"

  # --- S2: volume conservation (quantitative band) ---
  - name: mean_cell_volume_below_target
    classification: quantitative_band
    gate_class: acceptance_criterion
    measure: "mean cell volume over the run (voxels), relative to the target volume V"
    pass_if: "mean cell volume in [0.80·V, 1.00·V] (paper: mean ~60 vs target 68 ≈ 0.88·V)"
    cites: [savill1997]   # Sec 2 p.230

  # --- H3: group vs single migration (directional + ordering; graph-read magnitudes) ---
  - name: group_outpaces_single
    classification: directional
    gate_class: acceptance_criterion
    measure: "mean migration speed of a cohesive multi-cell group vs a single cell under imposed plane cAMP waves, swept over cell–medium adhesion J_cellmedium"
    pass_if: "group speed > single-cell speed at every J tested, and both decline monotonically as J_cellmedium increases"
    cites: [savill1997]   # Fig 4 (values graph-read; we test the robust ordering/monotonicity, not absolute µm/min)

  # --- H2: prestalk sorting to the anterior (directional + endpoint band) ---
  - name: prestalk_sorts_to_anterior
    classification: directional
    gate_class: acceptance_criterion
    measure: "fraction of prestalk cells located in the anterior/front region of the aggregate vs time"
    pass_if: "fraction rises monotonically (allowing noise) and the endpoint exceeds the start by a clear margin, ending in [0.15, 0.55] (paper: ~2% → ~38%, i.e. partial sorting; a near-100% endpoint would be over-claiming)"
    cites: [savill1997]   # Fig 5 (graph-read, 'rough percentage'); 'anterior end' undefined → we declare the region

  # --- S8: scroll-wave mechanism of slug movement (ordinal) ---
  - name: wave_propagation_and_forward_crawl
    classification: ordinal
    gate_class: acceptance_criterion
    measure: "cAMP wave propagation direction along the slug long axis, and net slug centre-of-mass displacement"
    pass_if: "cAMP waves propagate anterior→posterior along the slug axis and the slug centre-of-mass has a net forward displacement over the slug phase"
    cites: [savill1997]   # Sec 6 p.233 (qualitative mechanism; no speed given)
```

## Study-defined (NOT attributed to Savill — the paper gives no band)
Slug speed, length, width, aspect ratio, persistence time: report as study-defined
descriptive outputs, labelled as such, NOT as figure-match targets.

## Modeling decisions to declare (paper leaves open — choose + record, do not invent as the paper's)
Adhesion J matrix, autocycling `b`, volume stiffness `λ`, reduced lattice/cell
count, "anterior region" definition for the sorting metric, plane-wave geometry
for the group-vs-single experiment. Each recorded in the composite docstring /
study `model_settings` with `provenance: theory`.
