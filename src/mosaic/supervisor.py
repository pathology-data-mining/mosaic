"""Keep the web UI running: restart it when it exits abnormally.

Used in the Docker image (``MOSAIC_SUPERVISE=1``). The UI runs as a child
process; when it exits non-zero (including the deliberate exit from
``mosaic.health`` after a fatal CUDA error or a wedged analysis) it is started
again. Repeated crashes within a short window stop the loop so a broken
deployment fails visibly instead of restarting forever.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections import deque

from loguru import logger

MAX_RESTARTS = 5
RESTART_WINDOW_SEC = 30 * 60


def supervise(argv: list[str], max_restarts: int = MAX_RESTARTS) -> int:
    """Run the UI with argv in a child process, restarting it on failure."""
    env = {**os.environ, "MOSAIC_SUPERVISE": "0", "MOSAIC_SUPERVISED": "1"}
    cmd = [sys.executable, "-m", "mosaic.gradio_app", *argv]
    restarts: deque[float] = deque()
    stopping = False
    child = None

    def _forward(signum, _frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    signal.signal(signal.SIGTERM, _forward)
    signal.signal(signal.SIGINT, _forward)

    logger.info("Supervising the Mosaic UI (restarts it if it exits abnormally)")
    while True:
        child = subprocess.Popen(cmd, env=env)  # pylint: disable=consider-using-with
        code = child.wait()
        if stopping or code == 0:
            return code
        now = time.monotonic()
        restarts.append(now)
        while restarts and now - restarts[0] > RESTART_WINDOW_SEC:
            restarts.popleft()
        if len(restarts) > max_restarts:
            logger.error(
                f"Mosaic exited {len(restarts)} times in "
                f"{RESTART_WINDOW_SEC // 60} min; giving up (exit code {code})"
            )
            return code
        delay = min(2 ** len(restarts), 30)
        logger.warning(f"Mosaic exited with code {code}; restarting in {delay}s")
        time.sleep(delay)
