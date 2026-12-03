"""``mosaic`` console entry point: supervise the web UI, or run Mosaic directly.

Deliberately import-light. Under ``MOSAIC_SUPERVISE=1`` this process stays
alive for the whole deployment as the supervisor, so it must not import
torch, Mussel or the app (importing ``mosaic.hardware`` alone creates a CUDA
context, costing host RAM and GPU memory the analysis needs).
"""

from __future__ import annotations

import os
import sys

# Any of these means a CLI run (or an informational one), not the web UI.
_NON_UI_FLAGS = (
    "--slide-path",
    "--slide-csv",
    "--download-models-only",
    "--version",
    "--help",
    "-h",
)


def is_ui_launch(argv: list[str]) -> bool:
    return not any(arg.split("=", 1)[0] in _NON_UI_FLAGS for arg in argv)


def main() -> None:
    argv = sys.argv[1:]
    if os.environ.get("MOSAIC_SUPERVISE") == "1" and is_ui_launch(argv):
        # The UI runs as a child process and is restarted if it dies or asks
        # for a restart (fatal CUDA error, wedged analysis): see health.py.
        from mosaic.supervisor import supervise

        sys.exit(supervise(argv))

    from mosaic.gradio_app import main as app_main

    app_main()
