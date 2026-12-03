"""FIFO admission to the GPU for web-UI analyses.

The Analyze event runs several requests at once so that requests answered
from cached results never wait behind a long GPU analysis. Requests that need
the GPU take a slot here; while they wait they are told their position and an
estimated wait, and the slot holders' progress feeds the health watchdog.
"""

from __future__ import annotations

import itertools
import os
import statistics
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Callable, Optional

from mosaic.hardware import DEFAULT_CONCURRENCY_LIMIT

# Estimate for one GPU analysis before any has finished (one slide on a T4).
DEFAULT_JOB_SEC = 15 * 60


class GpuBusyError(RuntimeError):
    """Raised when too many analyses are already waiting for the GPU."""


class GpuQueue:
    """First-come, first-served GPU slots with wait-time estimates."""

    def __init__(self, slots: int, max_waiting: int = 10):
        self.slots = max(1, slots)
        self.max_waiting = max_waiting
        self._cond = threading.Condition()
        self._waiting: deque[int] = deque()
        # ticket -> {"start": monotonic, "progress": monotonic}
        self._running: dict[int, dict] = {}
        self._durations: deque[float] = deque(maxlen=20)
        self._tickets = itertools.count(1)
        self._owners: dict[int, str] = {}  # ticket -> owner, waiting or running

    # -- estimates ---------------------------------------------------------
    def _typical_job_sec(self) -> float:
        if self._durations:
            return statistics.median(self._durations)
        return DEFAULT_JOB_SEC

    def _wait_info(self, ticket: int) -> tuple[int, float]:
        """(analyses ahead of ticket, estimated seconds until it starts)."""
        now = time.monotonic()
        typical = self._typical_job_sec()
        position = self._waiting.index(ticket)
        remaining = sum(
            max(typical - (now - job["start"]), 0.1 * typical)
            for job in self._running.values()
        )
        eta = (remaining + position * typical) / self.slots
        return position + len(self._running), eta

    def _can_start(self, ticket: int) -> bool:
        return (
            bool(self._waiting)
            and self._waiting[0] == ticket
            and len(self._running) < self.slots
        )

    # -- slots -------------------------------------------------------------
    def acquire(
        self,
        on_wait: Optional[Callable[[int, float], None]] = None,
        poll_sec: float = 5.0,
        owner: Optional[str] = None,
    ) -> int:
        """Block until a GPU slot is free; return a ticket for release().

        on_wait(ahead, eta_sec) is called (outside the lock) every poll_sec
        while waiting; it may raise to give up. An owner (user) may hold only
        one ticket at a time, waiting or running.
        """
        with self._cond:
            if owner is not None and owner in self._owners.values():
                raise GpuBusyError(
                    "You already have an analysis running or waiting for the "
                    "GPU. Wait for it to finish, or cancel it, before starting "
                    "another."
                )
            if len(self._waiting) >= self.max_waiting:
                raise GpuBusyError(
                    f"Mosaic is busy: {len(self._waiting)} analyses are already "
                    "waiting for the GPU. Please try again later."
                )
            ticket = next(self._tickets)
            self._waiting.append(ticket)
            if owner is not None:
                self._owners[ticket] = owner
        try:
            while True:
                with self._cond:
                    if self._can_start(ticket):
                        self._waiting.popleft()
                        now = time.monotonic()
                        self._running[ticket] = {"start": now, "progress": now}
                        self._cond.notify_all()
                        return ticket
                    ahead, eta = self._wait_info(ticket)
                if on_wait is not None:
                    on_wait(ahead, eta)
                with self._cond:
                    if not self._can_start(ticket):
                        self._cond.wait(timeout=poll_sec)
        except BaseException:
            with self._cond:
                self._owners.pop(ticket, None)
                if ticket in self._waiting:
                    self._waiting.remove(ticket)
                    self._cond.notify_all()
            raise

    def release(self, ticket: int) -> None:
        """Free the slot held by ticket and wake the next waiter."""
        with self._cond:
            job = self._running.pop(ticket, None)
            self._owners.pop(ticket, None)
            if job is not None:
                self._durations.append(time.monotonic() - job["start"])
            self._cond.notify_all()

    def touch(self, ticket: int) -> None:
        """Record progress for a running analysis (read by the watchdog)."""
        with self._cond:
            if ticket in self._running:
                self._running[ticket]["progress"] = time.monotonic()

    @contextmanager
    def slot(self, on_wait=None, poll_sec: float = 5.0):
        """Hold a GPU slot for the duration of a with-block."""
        ticket = self.acquire(on_wait=on_wait, poll_sec=poll_sec)
        try:
            yield ticket
        finally:
            self.release(ticket)

    def status(self) -> dict:
        """Slots, waiters and running jobs' ages (for /healthz and the watchdog)."""
        now = time.monotonic()
        with self._cond:
            return {
                "slots": self.slots,
                "waiting": len(self._waiting),
                "running": [
                    {
                        "age_sec": round(now - job["start"]),
                        "idle_sec": round(now - job["progress"]),
                    }
                    for job in self._running.values()
                ],
                "typical_job_sec": round(self._typical_job_sec()),
            }


def format_wait(ahead: int, eta_sec: float) -> str:
    """User-facing wait message."""
    minutes = max(1, round(eta_sec / 60))
    noun = "analysis" if ahead == 1 else "analyses"
    return (
        f"Waiting for the GPU: {ahead} {noun} ahead of yours "
        f"(about {minutes} min). Your analysis will start automatically."
    )


gpu_queue = GpuQueue(
    DEFAULT_CONCURRENCY_LIMIT,
    max_waiting=int(os.environ.get("MOSAIC_MAX_GPU_WAITING", "10")),
)
