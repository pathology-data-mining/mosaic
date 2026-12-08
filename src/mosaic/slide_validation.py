"""Check that an uploaded file is a readable whole-slide image.

The upload widget only filters by extension, so a renamed or truncated file
would otherwise fail deep inside segmentation with an unhelpful error. Slides
are opened with Mussel's WSI backend (the same reader segmentation uses) and
a small region is decoded, since some readers open lazily.
"""

from __future__ import annotations

import re
from pathlib import Path


def slide_read_error(path) -> str | None:
    """Return None if the file is a readable whole-slide image, else a reason."""
    path = Path(path)
    if not path.is_file():
        return f"{path.name}: file not found"
    try:
        from mussel.utils.wsi_backend import open_slide

        with open_slide(str(path)) as slide:
            # level_count is TiffSlide-only; level_dimensions is in every backend.
            level = len(slide.level_dimensions) - 1
            width, height = slide.level_dimensions[level]
            if width < 1 or height < 1:
                raise ValueError("slide has no pixels")
            slide.read_region((0, 0), level, (min(16, width), min(16, height)))
        return None
    except Exception as e:  # pylint: disable=broad-except
        # Readers append the offending bytes ("not a TIFF file b'not '");
        # they mean nothing to the person who uploaded the file.
        reason = (
            re.sub(r"\s+b(['\"])(?:\\.|(?!\1).)*\1\s*$", "", str(e)) or type(e).__name__
        )
        return f"{path.name} is not a readable whole-slide image ({reason})"
