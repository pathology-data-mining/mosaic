"""Stop a web-UI analysis that was cancelled, abandoned or ran too long.

Gradio can stop *delivering* a generator's output (Cancel button, closed
tab), but the analysis keeps running in its worker thread and holding the GPU.
A ``RunControl`` is checked cooperatively instead:

- at every pipeline stage (the progress callbacks), and
- on every tqdm step of the tile/feature loops, via a hook on
  ``gradio.helpers.Progress.__next__`` (Gradio routes tqdm iteration through
  the event's Progress object when ``track_tqdm=True``),

and raises ``AnalysisStopped`` when the user cancelled, the browser went away,
or a time limit passed.
"""

from __future__ import annotations

import os
import threading
import time
import weakref
from typing import Callable, Optional

from mosaic.hardware import IS_HF_SPACES


def _minutes_env(name: str, spaces_default: float) -> Optional[float]:
    """Limit in seconds; defaults apply on HF Spaces only. 0 disables."""
    raw = os.environ.get(name)
    minutes = float(raw) if raw else (spaces_default if IS_HF_SPACES else 0)
    return minutes * 60 if minutes > 0 else None


# GPU time for one run, checked before each new sample: later samples are
# skipped and the finished ones returned.
MAX_RUN_SEC = _minutes_env("MOSAIC_MAX_RUN_MINUTES", 90)
# Hard limit for a single sample (the largest TCGA slides take ~20 min on T4).
MAX_SAMPLE_SEC = _minutes_env("MOSAIC_MAX_SAMPLE_MINUTES", 45)


# GPU-free limits on the public Space: slides per run (0 = no limit).
MAX_SLIDES_PER_RUN = int(
    os.environ.get("MOSAIC_MAX_SLIDES_PER_RUN", "10" if IS_HF_SPACES else "0")
)


class AnalysisStopped(BaseException):
    """The analysis was stopped on purpose; str(e) is the user-facing reason.

    A BaseException so that broad ``except Exception`` handlers inside the
    pipeline (e.g. one failing Paladin model is recorded and skipped) cannot
    swallow it; analyze_slides catches it explicitly.
    """


class RunControl:
    """Cancellation flag plus time limits for one analysis run."""

    def __init__(
        self,
        alive: Optional[Callable[[], bool]] = None,
        max_run_sec: Optional[float] = MAX_RUN_SEC,
        max_sample_sec: Optional[float] = MAX_SAMPLE_SEC,
    ):
        self._alive = alive
        self._reason: Optional[str] = None
        self.max_run_sec = max_run_sec
        self.max_sample_sec = max_sample_sec
        self.gpu_started: Optional[float] = None
        self.sample_started: Optional[float] = None
        self.on_tick: Optional[Callable[[], None]] = None

    def cancel(self, reason: str = "Analysis cancelled.") -> None:
        if self._reason is None:
            self._reason = reason

    def start_gpu(self) -> None:
        self.gpu_started = time.monotonic()

    def start_sample(self) -> None:
        self.sample_started = time.monotonic()

    def run_budget_exceeded(self) -> bool:
        """True once this run has used its GPU time (checked between samples)."""
        return (
            self.max_run_sec is not None
            and self.gpu_started is not None
            and time.monotonic() - self.gpu_started > self.max_run_sec
        )

    def check(self) -> None:
        """Raise AnalysisStopped if the run should stop now."""
        if self.on_tick is not None:
            self.on_tick()
        if self._reason is None and self._alive is not None and not self._alive():
            self._reason = "The browser disconnected; analysis stopped."
        if self._reason is not None:
            raise AnalysisStopped(self._reason)
        if (
            self.max_sample_sec is not None
            and self.sample_started is not None
            and self.gpu_started is not None
            and time.monotonic() - self.sample_started > self.max_sample_sec
        ):
            minutes = round(self.max_sample_sec / 60)
            self._reason = (
                f"This sample took longer than {minutes} min, the limit for one "
                "sample on the public Space. Large slides can be analyzed with "
                "the Mosaic command line or Docker image."
            )
            raise AnalysisStopped(self._reason)


# -- registry ---------------------------------------------------------------
_lock = threading.Lock()
# A session can briefly have two runs (Cancel, then Analyze again before the
# first reaches a check), so keep every run per session.
_by_session: dict[str, set[RunControl]] = {}
_by_progress: "weakref.WeakKeyDictionary[object, RunControl]" = (
    weakref.WeakKeyDictionary()
)


def register(rc: RunControl, session_hash: Optional[str], progress=None) -> None:
    with _lock:
        if session_hash:
            _by_session.setdefault(session_hash, set()).add(rc)
        if progress is not None:
            try:
                _by_progress[progress] = rc
            except TypeError:  # not weak-referenceable (e.g. a test stub)
                pass


def unregister(rc: RunControl, session_hash: Optional[str]) -> None:
    with _lock:
        runs = _by_session.get(session_hash or "")
        if runs is not None:
            runs.discard(rc)
            if not runs:
                del _by_session[session_hash]
        for key in [k for k, v in _by_progress.items() if v is rc]:
            del _by_progress[key]


def cancel_session(session_hash: Optional[str]) -> bool:
    """Cancel every run started from this browser session; True if any."""
    with _lock:
        runs = list(_by_session.get(session_hash or "", ()))
    for rc in runs:
        rc.cancel()
    return bool(runs)


def gradio_event_alive() -> Optional[Callable[[], bool]]:
    """A callable reporting whether the current Gradio event's client is
    still connected (Gradio marks the job dead when its stream closes).

    Gradio's /cancel endpoint (API clients) waits for the running step to
    finish before it marks anything, so it cannot be seen from here; the
    Cancel button sets the run's flag directly instead (cancel_session).
    """
    try:
        from gradio.context import LocalContext

        blocks = LocalContext.blocks.get(None)
        event_id = LocalContext.event_id.get(None)
        queue = blocks._queue  # pylint: disable=protected-access
        event = queue.event_ids_to_events.get(event_id)
    except Exception:  # pylint: disable=broad-except
        return None
    if event is None:
        return None
    return lambda: getattr(event, "alive", True)


def install_progress_hook() -> None:
    """Check the owning run on every tqdm step Gradio tracks (idempotent)."""
    from gradio.helpers import Progress

    if getattr(Progress.__next__, "_mosaic_hook", False):
        return
    original = Progress.__next__

    def __next__(self):
        rc = _by_progress.get(self)
        if rc is not None:
            rc.check()
        return original(self)

    __next__._mosaic_hook = True  # type: ignore[attr-defined]
    Progress.__next__ = __next__  # type: ignore[method-assign]
