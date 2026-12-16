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
    # the readable page the app serves from LICENSE (HF's raw view is unwrapped)
    assert meta["license_link"] == "https://raylim-mosaic.hf.space/terms"
    assert "Terms of Use" in (ROOT / "LICENSE").read_text()[:200]


def test_no_open_source_license_is_declared():
    meta = _front_matter()
    assert meta["license"] not in {"apache-2.0", "mit", "bsd-3-clause", "gpl-3.0"}


def test_the_terms_page_shows_all_of_license_verbatim():
    import html
    import re

    from mosaic.ui.app import terms_html

    page = terms_html()
    squash = lambda s: "".join(s.split())  # noqa: E731
    text = squash(html.unescape(re.sub(r"<[^>]+>", "", page)))
    paragraphs = re.split(r"\n\s*\n", (ROOT / "LICENSE").read_text())
    for paragraph in filter(str.strip, paragraphs):
        assert squash(paragraph) in text, paragraph[:60]
    assert 'href="mailto:' in page and "Back to Mosaic" in page
