"""Tests for the mosaic entry point and its supervisor routing."""

import subprocess
import sys
from unittest.mock import patch

import pytest

from mosaic import launcher


@pytest.mark.parametrize(
    "argv, ui",
    [
        ([], True),
        (["--server-port", "7861", "--share"], True),
        (["--slide-path", "x.svs", "--output-dir", "o"], False),
        (["--slide-csv=s.csv"], False),
        (["--download-models-only"], False),
        (["--help"], False),
        (["--slide-p", "x.svs"], False),  # argparse abbreviation
        (["--download"], False),
        (["--server-p", "7861"], True),
    ],
)
def test_ui_detection(argv, ui):
    assert launcher.is_ui_launch(argv) is ui


def test_supervises_ui_only_when_enabled(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mosaic"])
    monkeypatch.setenv("MOSAIC_SUPERVISE", "1")
    with patch("mosaic.supervisor.supervise", return_value=0) as sup:
        with pytest.raises(SystemExit):
            launcher.main()
    sup.assert_called_once_with([])

    monkeypatch.setattr(sys, "argv", ["mosaic", "--slide-path", "x.svs"])
    with (
        patch("mosaic.supervisor.supervise") as sup,
        patch("mosaic.gradio_app.main") as app,
    ):
        launcher.main()
    sup.assert_not_called()
    app.assert_called_once()


def test_supervisor_process_stays_light():
    """The long-lived supervisor must not load torch or create a CUDA context."""
    code = (
        "import sys, mosaic.launcher, mosaic.supervisor; "
        "print(sorted(m for m in ('torch', 'mussel', 'gradio', 'pandas') "
        "if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.stdout.strip() == "[]", out.stdout + out.stderr[-1000:]
