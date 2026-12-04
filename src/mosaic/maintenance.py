"""Housekeeping for long-running deployments (HF Spaces).

Per-session result folders (``<tmp>/mosaic_user_data/<session_hash>``) and
temporary folders for re-analysing stored slides (``<tmp>/mosaic_slide_*``)
were never removed, so a busy public Space slowly filled its disk.
``reap_ephemeral`` deletes them once they are older than a TTL. Per-user
storage folders (which hold ``slides/``, ``results/`` or
``storage_info.json``) live in the same base directory and are never touched
here; they are bounded by the per-user quota instead.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

from loguru import logger

SESSION_TTL_SEC = int(os.environ.get("MOSAIC_SESSION_TTL_HOURS", "12")) * 3600
# Under disk pressure, reap more aggressively.
DISK_PRESSURE_PERCENT = 90.0
DISK_PRESSURE_TTL_SEC = 3600

_USER_STORAGE_MARKERS = ("slides", "results", "storage_info.json")


def _is_user_storage_dir(path: Path) -> bool:
    return any((path / marker).exists() for marker in _USER_STORAGE_MARKERS)


def _age_sec(path: Path, now: float) -> float:
    """Age of the most recently modified entry in path (or path itself)."""
    latest = path.stat().st_mtime
    for child in path.rglob("*"):
        try:
            latest = max(latest, child.lstat().st_mtime)
        except OSError:
            continue
    return now - latest


def touch_dirs(paths) -> None:
    """Mark folders as in use so reap_ephemeral does not delete them.

    A long analysis writes nothing to its session folder until the end, and a
    re-analysed stored slide is read through a ``mosaic_slide_*`` symlink
    folder; refreshing their mtimes keeps them younger than the TTL.
    """
    for path in paths:
        try:
            os.utime(path)
        except OSError:
            pass


def reap_ephemeral(
    tmp_root: Path | None = None,
    ttl_sec: float | None = None,
    now: float | None = None,
) -> int:
    """Delete stale per-session and temporary slide folders.

    Args:
        tmp_root: Temp directory to clean (default: tempfile.gettempdir()).
        ttl_sec: Delete folders not modified for this long. Default:
            SESSION_TTL_SEC, or DISK_PRESSURE_TTL_SEC when the disk is
            at least DISK_PRESSURE_PERCENT full.
        now: Current time (for tests).

    Returns:
        Number of folders deleted.
    """
    tmp_root = Path(tmp_root or tempfile.gettempdir())
    now = time.time() if now is None else now
    if ttl_sec is None:
        ttl_sec = SESSION_TTL_SEC
        try:
            usage = shutil.disk_usage(tmp_root)
            if usage.used / usage.total * 100 >= DISK_PRESSURE_PERCENT:
                ttl_sec = min(ttl_sec, DISK_PRESSURE_TTL_SEC)
                logger.warning(
                    f"Disk {usage.used / usage.total:.0%} full; reaping "
                    f"session data older than {ttl_sec / 3600:.0f}h"
                )
        except OSError:
            pass

    candidates = []
    user_data = tmp_root / "mosaic_user_data"
    if user_data.is_dir():
        candidates += [
            p for p in user_data.iterdir() if p.is_dir() and not _is_user_storage_dir(p)
        ]
    candidates += [p for p in tmp_root.glob("mosaic_slide_*") if p.is_dir()]

    deleted = 0
    for path in candidates:
        try:
            if path.is_symlink() or _age_sec(path, now) < ttl_sec:
                continue
            shutil.rmtree(path)
            deleted += 1
        except OSError as e:
            logger.warning(f"Could not remove stale folder {path}: {e}")
    if deleted:
        logger.info(f"Removed {deleted} stale session/temp folder(s) from {tmp_root}")
    return deleted
