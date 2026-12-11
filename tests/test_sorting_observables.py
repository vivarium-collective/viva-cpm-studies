"""The gg1993 live sorting observables derived from the type_field raster.

Spec-level checks on synthetic type grids (no simulation), so they stay fast. The
end-to-end directional check (heterotypic falls, light-surface rises as a real run
sorts) is covered by the composite run; here we pin the metric definitions.
"""
import numpy as np
import process_bigraph as pb
import pytest

from viva_cpm_studies.gg1993.sorting_observables import (
    SortingObservables,
    sorting_observables,
)
from viva_cpm_studies.gg1993.types import MEDIUM, DARK, LIGHT


def _sorted_grid(n=12):
    """A fully sorted colony: a dark core wrapped in a light shell, on medium."""
    g = np.full((n, n), MEDIUM, dtype=np.int64)
    g[2:-2, 2:-2] = LIGHT          # light block
    g[4:-4, 4:-4] = DARK           # dark core inside it
    return g


def _mixed_grid(n=12):
    """A checkerboard of dark/light (maximally mixed), on medium border."""
    g = np.full((n, n), MEDIUM, dtype=np.int64)
    inner = np.indices((n - 4, n - 4)).sum(axis=0) % 2
    g[2:-2, 2:-2] = np.where(inner == 0, DARK, LIGHT)
    return g


def test_sorted_colony_has_low_mixing_and_a_light_surface_dark_core():
    o = sorting_observables(_sorted_grid())
    # A dark core wrapped in a light shell has a thin dark-light interface, so some
    # heterotypic contact is inherent; the sorted signal is the clean surface/core.
    assert o["heterotypic_fraction"] < 0.25           # contact confined to the interface
    assert o["light_surface_fraction"] == 1.0         # only light touches medium
    assert o["dark_interior_fraction"] == 1.0         # no dark touches medium


def test_mixed_colony_has_high_mixing():
    mixed = sorting_observables(_mixed_grid())
    sorted_ = sorting_observables(_sorted_grid())
    assert mixed["heterotypic_fraction"] > sorted_["heterotypic_fraction"]
    assert mixed["heterotypic_fraction"] > 0.5        # a checkerboard is mostly unlike
    # a mixed colony buries far less dark than a sorted one
    assert mixed["dark_interior_fraction"] < sorted_["dark_interior_fraction"]


def test_all_observables_are_fractions_in_unit_range():
    for grid in (_sorted_grid(), _mixed_grid()):
        for v in sorting_observables(grid).values():
            assert 0.0 <= v <= 1.0


def test_non_2d_type_field_is_rejected_by_the_pure_fn_but_skipped_by_the_step():
    with pytest.raises(ValueError):
        sorting_observables(np.array(0))                 # scalar -> explicit error
    step = SortingObservables({}, core=pb.allocate_core())
    assert step.update({"type_field": np.array(0)}) == {}   # t=0 empty -> skip, no raise
    assert step.update({}) == {}                             # no input yet -> skip


def test_step_outputs_overwrite_floats():
    step = SortingObservables({}, core=pb.allocate_core())
    out = step.outputs()
    assert out == {
        "heterotypic_fraction": "overwrite[float]",
        "light_surface_fraction": "overwrite[float]",
        "dark_interior_fraction": "overwrite[float]",
    }
    got = step.update({"type_field": _sorted_grid()})
    assert set(got) == set(out)
