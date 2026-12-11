"""The gg1993 differential-adhesion knob (plan 2027 §1.5 "vary adhesion").

A fresh session varies one continuous parameter — the light-dark contact energy
J_ld — to drive how sharply the cells sort, through the composite's `j_ld`
parameter with no custom code. These are spec-level checks (no simulation), so
they stay fast.
"""
from viva_cpm_studies.composites.gg1993 import composite_document, gg1993, _STUDY_SLUGS
from viva_cpm_studies.gg1993.types import DARK, LIGHT


def _ld_energy(doc):
    """The light-dark contact energy in a composite document's CPM spec."""
    for c in doc["cpm"]["config"]["spec"]["contact"]:
        if {c["a"], c["b"]} == {int(DARK), int(LIGHT)}:
            return c["j"]
    raise AssertionError("no light-dark contact entry in the spec")


def test_default_j_ld_is_the_studys_own_value():
    # cell_sorting's paper J_ld (params._SORT_J = _J(14, 2, 11, 16, 16)).
    assert _ld_energy(composite_document("cell_sorting")) == 11.0
    assert _ld_energy(gg1993(study="cell_sorting")) == 11.0  # generator, no knob


def test_j_ld_knob_overrides_only_the_light_dark_contact():
    base = composite_document("cell_sorting")
    knobbed = composite_document("cell_sorting", j_ld=3.0)
    assert _ld_energy(knobbed) == 3.0
    # every other contact pair is untouched by the knob
    others = lambda d: {(min(c["a"], c["b"]), max(c["a"], c["b"])): c["j"]
                        for c in d["cpm"]["config"]["spec"]["contact"]
                        if {c["a"], c["b"]} != {int(DARK), int(LIGHT)}}
    assert others(base) == others(knobbed)


def test_knob_is_exposed_on_the_generator_and_threads_through():
    assert _ld_energy(gg1993(study="cell_sorting", j_ld=30.0)) == 30.0
    assert _ld_energy(gg1993(study="cell_sorting", j_ld=2.0)) == 2.0


def test_knob_applies_across_all_slugs_without_breaking_the_spec():
    for slug in _STUDY_SLUGS:
        assert _ld_energy(composite_document(slug, j_ld=7.5)) == 7.5
