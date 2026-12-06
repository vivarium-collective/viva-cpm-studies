from viva_cpm_studies.dicty.smoke import (
    MIN_STREAM, SMOKE_MCS, run_streaming_smoke)


def test_streaming_smoke_runs_and_streams():
    out = run_streaming_smoke(mcs=SMOKE_MCS)
    assert len(out["centroid_trajectory"]) == SMOKE_MCS
    assert out["streaming_metric"] > MIN_STREAM


def test_dicty_public_exports():
    from viva_cpm_studies.dicty import (  # noqa: F401
        CampParams, ExcitableField, WavefrontChemotaxis, migration_speed)
