"""Gradio rejects calls to handlers whose ``profile`` parameter is annotated
``gr.OAuthProfile`` (not Optional) when nobody is signed in to Gradio's own
OAuth. That broke My Files / My Results in local debug mode, which needs no
login. Handlers must annotate ``profile`` as ``Optional[gr.OAuthProfile]``.
"""

import re
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parent.parent / "src" / "mosaic" / "ui"


@pytest.mark.parametrize("path", sorted(UI.glob("*.py")), ids=lambda p: p.name)
def test_profile_params_are_optional(path):
    bare = re.findall(r"profile:\s*gr\.OAuthProfile\b", path.read_text())
    assert not bare, f"{path.name}: use Optional[gr.OAuthProfile] for profile"
