"""The gg1993 composite must DECLARE its emitted stores so a workbench connector
run surfaces them — the movie raster and the sorting observables.

Two declarations are needed, for two sinks:
- top-level stores in composite_document: the loom trajectory's emit set is derived
  from the BUILT state (run_runner._light_store_paths), so a store the processes only
  populate at runtime is absent from the per-tick SQLite history and render_movie /
  the observables viz never see it. Declaring type_field + the observables as
  top-level stores puts them in the loom trajectory.
- emitters=[ParquetEmitter(paths=...)] on the generator: persists the observable
  series to parquet at full fidelity so the study's behavior_tests are evaluable.

Without these a run records only global_time (the safe-temporal fallback) — the bug
this guards against.
"""
from process_bigraph.composite_generator import emitter_defaults, _REGISTRY, discover_generators
from vivarium_workbench.lib.composite_resolve import declared_emit_paths

from viva_cpm_studies.composites.gg1993 import composite_document
import viva_cpm_studies.composites.gg1993  # noqa: F401  (register the generator)

_EMITTED = ["type_field", "heterotypic_fraction",
            "light_surface_fraction", "dark_interior_fraction"]


def test_composite_declares_emitted_stores_at_top_level():
    doc = composite_document("cell_sorting")
    for store in _EMITTED:
        assert store in doc, f"{store} not declared as a top-level store -> absent from the loom trajectory"
    # type_field is a 2-D (ny, nx) grid so render_movie can animate it
    tf = doc["type_field"]
    assert len(tf) == 90 and all(len(row) == 90 for row in tf)


def test_generator_declares_emitters_for_the_observable_series():
    if not _REGISTRY:
        discover_generators()
    entry = _REGISTRY.get("viva_cpm_studies.composites.gg1993.gg1993")
    assert entry is not None
    paths = declared_emit_paths(emitter_defaults(entry))
    for store in _EMITTED:
        assert store in paths, f"{store} not in the generator's declared emit paths"


def test_declared_stores_coexist_with_the_process_outputs():
    # the CPMProcess still writes type_field and the Step still writes the scalars;
    # declaring the stores must not break the output wiring.
    doc = composite_document("cell_sorting")
    assert doc["cpm"]["outputs"]["type_field"] == ["type_field"]
    assert doc["sorting"]["outputs"]["heterotypic_fraction"] == ["heterotypic_fraction"]
