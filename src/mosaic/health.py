"""Detect states a running app cannot recover from, and restart it.

- A fatal CUDA error (e.g. an illegal memory access) poisons the CUDA context
  for the whole process, so every later analysis fails.
- A wedged analysis (no progress for a long time) holds the GPU slot forever.

Either marks the process unhealthy (reported by ``/healthz``). Under the
supervisor (``MOSAIC_SUPERVISE=1``, set in the Docker image) the process then
exits and is restarted; otherwise it keeps running and only reports.
"""

from __future__ import annotations

import gc
import os
import threading
import time

from loguru import logger

RESTART_EXIT_CODE = 75  # EX_TEMPFAIL: ask the supervisor for a restart
WEDGED_SEC = float(os.environ.get("MOSAIC_WEDGED_MINUTES", "60")) * 60
RESTART_DELAY_SEC = 10  # let the error reach the browser first

_lock = threading.Lock()
_state = {"healthy": True, "reason": None, "since": None, "restarting": False}


def is_supervised() -> bool:
    return os.environ.get("MOSAIC_SUPERVISED") == "1"


def is_healthy() -> bool:
    with _lock:
        return _state["healthy"]


def mark_unhealthy(reason: str) -> None:
    with _lock:
        if not _state["healthy"]:
            return
        _state.update(healthy=False, reason=reason, since=time.time())
    logger.error(f"Mosaic is unhealthy: {reason}")
    _record_in_telemetry(reason)


def _record_in_telemetry(reason: str) -> None:
    """Record the unhealthy state as a telemetry failure, so the daily report
    shows it (the supervisor's restart is otherwise only in the Space logs).
    Best effort: the event is written locally now and uploaded in the
    background, before a restart if there is time."""
    try:
        from mosaic.telemetry import TelemetryTracker

        tracker = TelemetryTracker.get_instance()
        tracker.log_failure_event(
            error_type="AppUnhealthy", error_message=reason, error_stage="health"
        )
        threading.Thread(target=tracker.upload_to_hf, daemon=True).start()
    except Exception as e:  # pylint: disable=broad-except
        logger.warning(f"Could not record the unhealthy state in telemetry: {e}")


def request_restart(delay_sec: float = RESTART_DELAY_SEC) -> None:
    """Exit for a supervisor restart (no-op when not supervised)."""
    if not is_supervised():
        logger.error("Not supervised; restart the app to recover.")
        return
    with _lock:
        if _state["restarting"]:
            return
        _state["restarting"] = True
    logger.error(f"Restarting Mosaic in {delay_sec:.0f}s")

    def _exit():
        time.sleep(delay_sec)
        os._exit(RESTART_EXIT_CODE)  # pylint: disable=protected-access

    threading.Thread(target=_exit, daemon=True).start()


def cuda_usable() -> bool:
    """Run a tiny CUDA op; False if the CUDA context is broken."""
    try:
        import torch

        if not torch.cuda.is_available():
            return True
        x = torch.ones(1, device="cuda")
        (x + 1).item()
        torch.cuda.synchronize()
        return True
    except Exception:  # pylint: disable=broad-except
        return False


def handle_analysis_error(exc: BaseException) -> None:
    """After a failed analysis, recover GPU memory or restart if CUDA is broken."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            return
    except Exception:  # pylint: disable=broad-except
        pass
    if not cuda_usable():
        mark_unhealthy(f"CUDA unusable after {type(exc).__name__}: {exc}")
        request_restart()


def check_wedged(gpu_status: dict, wedged_sec: float = WEDGED_SEC) -> bool:
    """Restart when a GPU analysis has made no progress for wedged_sec."""
    for job in gpu_status.get("running", []):
        if job["idle_sec"] >= wedged_sec:
            mark_unhealthy(
                f"an analysis made no progress for {job['idle_sec'] // 60} min "
                f"(running {job['age_sec'] // 60} min)"
            )
            request_restart(delay_sec=0)
            return True
    return False


def release_memory() -> None:
    """Return freed heap memory to the OS.

    glibc keeps freed memory (e.g. temporary CPU copies of model weights) in
    the process, where it still counts toward the container's limit;
    malloc_trim hands it back (~1.7 GB after an analysis in profiling).
    """
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc (e.g. macOS)
        pass


def _cgroup_memory() -> dict:
    """Container memory use and limit (cgroup v2, else v1), in bytes.

    This is what an out-of-memory kill is judged against; /proc/meminfo shows
    the whole host.
    """
    candidates = [
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        (
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ),
    ]
    for used_path, limit_path in candidates:
        try:
            with open(used_path) as f:
                used = int(f.read().strip())
            with open(limit_path) as f:
                raw = f.read().strip()
        except (OSError, ValueError):
            continue
        limit = None if raw == "max" or int(raw) >= 2**60 else int(raw)
        return {"used": used, "limit": limit, "anon": _cgroup_anon(used_path)}
    return {}


def _cgroup_anon(used_path: str):
    """Anonymous (non-file-cache) memory: what an OOM kill really depends on.
    memory.current also counts page cache, which is reclaimed first."""
    stat_path, key = (
        ("/sys/fs/cgroup/memory.stat", "anon")
        if used_path.startswith("/sys/fs/cgroup/memory.current")
        else ("/sys/fs/cgroup/memory/memory.stat", "rss")
    )
    try:
        with open(stat_path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return None


def memory_status() -> dict:
    """Process, container and host memory in GB (to spot creep before an OOM)."""
    gb = lambda n: round(n / 2**30, 2)  # noqa: E731
    out: dict = {}
    try:
        import psutil

        vm = psutil.virtual_memory()
        out.update(
            rss_gb=gb(psutil.Process().memory_info().rss),
            host_available_gb=gb(vm.available),
            host_total_gb=gb(vm.total),
        )
    except Exception:  # pylint: disable=broad-except
        pass
    cg = _cgroup_memory()
    if cg:
        out["container_used_gb"] = gb(cg["used"])  # includes page cache
        if cg.get("anon") is not None:
            out["container_anon_gb"] = gb(cg["anon"])
        if cg["limit"] is not None:
            out["container_limit_gb"] = gb(cg["limit"])
    return out


def health_report(gpu_status: dict) -> tuple[dict, int]:
    """(JSON body, HTTP status) for /healthz."""
    with _lock:
        state = dict(_state)
    body = {
        "status": "ok" if state["healthy"] else "unhealthy",
        "reason": state["reason"],
        "gpu": gpu_status,
        "memory": memory_status(),
    }
    return body, 200 if state["healthy"] else 503


def _reset_for_tests() -> None:
    with _lock:
        _state.update(healthy=True, reason=None, since=None, restarting=False)
