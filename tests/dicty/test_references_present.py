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
