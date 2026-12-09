# viva-cpm-studies

> **[Open the read-only workbench](https://vivaworkbench.org/app/?data=https%3A%2F%2Fvivarium-collective.github.io%2Fviva-cpm-studies%2Fworkbench)** to browse this workspace's composites, studies, and results in your browser — or run it locally with `vivarium-workbench serve --workspace .`.

[![workspace-ci](https://github.com/vivarium-collective/viva-cpm-studies/actions/workflows/workspace-ci.yml/badge.svg)](https://github.com/vivarium-collective/viva-cpm-studies/actions/workflows/workspace-ci.yml)

The **studies and investigations** built on
[viva-cpm](https://github.com/vivarium-collective/viva-cpm) — the Rust-core
Cellular Potts Model framework — as a vivarium-workbench workspace.

The **engine** lives in [`viva-cpm`](https://github.com/vivarium-collective/viva-cpm)
(the `viva_cpm` package: the Rust CPM core, processes, couplings, metrics and
subcellular models). This repo holds the investigation content —
`workspace/` (28 studies + 4 investigations), `workspace.yaml`, and the
`viva_cpm_studies` package (the study composites, processes and visualizations
that the `study.yaml` `composite:` dotted paths resolve against).

Each `study.yaml` pins the engine it ran against —
`simulator: {package: viva-cpm, ref: "0.1.3", registry: pypi}` — so every result
is reproducible against an exact engine version. viva-cpm is installed from PyPI
as a prebuilt wheel, so the Rust core is **not** rebuilt here.

## Investigations

- **glazier-graner-1993** — reproduction of the classic differential-adhesion
  cell-sorting / annealing results (Glazier & Graner 1993).
- **chemotactic-recruitment** — adaptive/receptor chemotaxis recruitment ladders.
- **influenza-sego2022** — spatial influenza infection + immune response
  (Sego et al. 2022), including a systemic Price-2015 ODE arm.
- **endosymbiosis** — protrusion/enclosure phase diagrams.

28 studies under `workspace/studies/`, each exercising a
`viva_cpm_studies.composites.*` composite that builds on the `viva_cpm` engine.

## Run / browse

```bash
uv sync                 # installs the pinned engine (viva-cpm==0.1.3) + workbench
uv run pytest tests/    # the study test suite (integration against the engine)
# browse the studies, investigations and results in the vivarium-workbench.
```

## Relationship to viva-cpm

- **`viva-cpm`** — the engine package (`viva_cpm`): the Rust CPM core (2D/3D),
  `processes/`, `coupling.py`, `metrics.py`, `subcellular/` models. Depended on
  and pinned here; unchanged by this split, so its other consumers keep working.
- **`viva-cpm-studies`** (this repo) — the `viva_cpm_studies` package + the
  `workspace/` investigation content that builds on the engine.
