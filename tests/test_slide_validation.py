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


@pytest.mark.real_slide_check
def test_works_with_backends_without_level_count(tmp_path, monkeypatch):
    """cuCIM/OME-Zarr wrappers expose level_dimensions but not level_count."""
    import mussel.utils.wsi_backend as backend

    from mosaic.slide_validation import slide_read_error

    class MinimalSlide:
        level_dimensions = [(1000, 800), (250, 200)]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read_region(self, location, level, size):
            assert level == 1 and size == (16, 16)

    slide = tmp_path / "s.svs"
    slide.write_bytes(b"x")
    monkeypatch.setattr(backend, "open_slide", lambda path: MinimalSlide())
    assert slide_read_error(slide) is None


@pytest.mark.real_slide_check
def test_reader_byte_dumps_are_left_out_of_the_reason(tmp_path, monkeypatch):
    import sys
    import types

    from mosaic.slide_validation import slide_read_error

    path = tmp_path / "fake.svs"
    path.write_bytes(b"not a slide")

    def open_slide(_):
        raise ValueError("not a TIFF file b'not '")

    module = types.ModuleType("mussel.utils.wsi_backend")
    module.open_slide = open_slide
    monkeypatch.setitem(sys.modules, "mussel.utils.wsi_backend", module)
    assert slide_read_error(path) == (
        "fake.svs is not a readable whole-slide image (not a TIFF file)"
    )


@pytest.mark.real_slide_check
def test_quotes_in_a_real_message_are_kept(tmp_path, monkeypatch):
    import sys
    import types

    from mosaic.slide_validation import slide_read_error

    path = tmp_path / "x.svs"
    path.write_bytes(b"x")

    def open_slide(_):
        raise ValueError("cannot open 'myslide_b' as 'tiff'")

    module = types.ModuleType("mussel.utils.wsi_backend")
    module.open_slide = open_slide
    monkeypatch.setitem(sys.modules, "mussel.utils.wsi_backend", module)
    assert slide_read_error(path).endswith("(cannot open 'myslide_b' as 'tiff')")
