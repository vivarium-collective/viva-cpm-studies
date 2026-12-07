"""Dictyostelium reference papers are present (sha-pinned) and the extracted
cAMP kinetics doc carries the required fields."""
import hashlib
from pathlib import Path

import yaml

WS = Path(__file__).resolve().parents[2]

REQUIRED_KEYS = {"camp_diffusion_D", "wave_speed", "wave_period",
                 "refractory_period", "excitable_eqns", "chemotaxis_form"}


def refs_pdfs_by_key():
    data = yaml.safe_load((WS / "workspace.yaml").read_text())
    return {e["bib_key"]: e for e in data["references_pdfs"]}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_four_pdfs_present_with_sha():
    for key in ("savill1997", "maree1999", "maree2001", "maree2002"):
        entry = refs_pdfs_by_key()[key]
        p = WS / entry["path"]
        assert p.exists() and sha256(p) == entry["sha256"]


def test_kinetics_doc_has_required_fields():
    doc = (WS / "workspace/references/dicty-cAMP-kinetics.md").read_text()
    for k in REQUIRED_KEYS:
        assert k in doc, f"missing {k}"


def _walk(node, path=""):
    if isinstance(node, dict):
        has_num = any(k.startswith("value") and isinstance(v, (int, float))
                      and not isinstance(v, bool) for k, v in node.items())
        if has_num:
            yield path, node
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}")


def test_bands_yaml_every_numeric_entry_has_source():
    p = WS / "workspace/references/dicty_bands.yaml"
    assert p.exists()
    data = yaml.safe_load(p.read_text())
    entries = list(_walk(data))
    assert len(entries) >= 15
    for path, d in entries:
        assert isinstance(d.get("source"), str) and d["source"].strip(), f"no source at {path}"
    for k in ("wave_speed_rel", "refractory_rel", "wave_period_rel"):
        assert data["tolerances"][k]["source"]
    wp = data["wave_period"]
    assert wp["value_min"] < wp["value_max"] and "value" not in wp
