"""Tests for whole-slide image validation."""

import sys
from pathlib import Path

import pytest

from mosaic.slide_validation import slide_read_error

REAL_SLIDE = Path(__file__).parent / "testdata" / "948176.svs"


@pytest.fixture(autouse=True)
def real_mussel_modules():
    """conftest.py mocks mussel; these tests need the real WSI reader."""
    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "mussel" or k.startswith("mussel.")
    }
    yield
    sys.modules.update(saved)


def test_renamed_text_file_rejected(tmp_path):
    fake = tmp_path / "not_a_slide.svs"
    fake.write_text("hello")
    err = slide_read_error(fake)
    assert err and "not a readable whole-slide image" in err


def test_truncated_file_rejected(tmp_path):
    fake = tmp_path / "truncated.tiff"
    fake.write_bytes(b"II*\x00" + b"\x00" * 16)
    assert slide_read_error(fake)


def test_missing_file_rejected(tmp_path):
    assert "not found" in slide_read_error(tmp_path / "nope.svs")


@pytest.mark.skipif(not REAL_SLIDE.exists(), reason="test slide not available")
def test_real_slide_accepted():
    assert slide_read_error(REAL_SLIDE) is None
