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
    # HF renders TERMS.md in the repo browser, which (unlike the app's /terms page)
    # is there while the Space sleeps or rebuilds; its raw LICENSE view is unwrapped
    assert (
        meta["license_link"]
        == "https://huggingface.co/spaces/raylim/mosaic/blob/main/TERMS.md"
    )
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


def test_terms_md_has_all_of_license_verbatim():
    """TERMS.md is the formatted copy the Space page links to; LICENSE governs."""
    import re

    terms = (ROOT / "TERMS.md").read_text()
    paragraphs = re.split(r"\n\s*\n", (ROOT / "LICENSE").read_text())
    blocks = {" ".join(b.split()) for b in re.split(r"\n\s*\n", terms)}
    title, *body = [p for p in paragraphs if p.strip()]
    assert terms.startswith(f"# {title.strip()}\n")
    for paragraph in body:
        assert " ".join(paragraph.split()) in blocks, paragraph[:60]


def test_the_terms_name_mosaic():
    """The terms were copied from Paladin's and named Paladin throughout."""
    text = (ROOT / "LICENSE").read_text()
    assert text.startswith("Mosaic Terms of Use")
    assert (
        "Paladin" not in text and "github.com/pathology-data-mining/paladin" not in text
    )
    assert "https://huggingface.co/spaces/raylim/mosaic" in text
