"""The Space's README metadata (what Hugging Face shows on the Space page)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _front_matter():
    text = (ROOT / "README.md").read_text()
    assert text.startswith("---\n")
    return yaml.safe_load(text.split("---\n")[1])


def test_the_space_license_points_at_the_terms_in_license():
    """It said apache-2.0, contradicting the MSK terms in LICENSE."""
    meta = _front_matter()
    assert meta["license"] == "other"
    assert meta["license_link"] == "LICENSE"
    assert (ROOT / meta["license_link"]).exists()
    assert "Terms of Use" in (ROOT / "LICENSE").read_text()[:200]


def test_no_open_source_license_is_declared():
    meta = _front_matter()
    assert meta["license"] not in {"apache-2.0", "mit", "bsd-3-clause", "gpl-3.0"}
