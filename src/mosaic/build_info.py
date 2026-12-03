"""Runtime build information helpers for Mosaic."""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger


def _clean(value: str | None) -> str | None:
    """Normalize empty and placeholder build values to None."""
    if not value:
        return None
    value = value.strip()
    if not value or value.lower() in {"unknown", "unset"}:
        return None
    return value


def get_build_sha() -> str | None:
    """Return the build SHA injected into the runtime, if present."""
    return _clean(
        os.environ.get("MOSAIC_BUILD_SHA")
        or os.environ.get("GIT_SHA")
        or os.environ.get("SOURCE_COMMIT")
    )


def get_image_tag() -> str | None:
    """Return the image tag injected into the runtime, if present."""
    return _clean(os.environ.get("MOSAIC_IMAGE_TAG"))


def get_image_digest() -> str | None:
    """Return the image digest injected into the runtime, if present."""
    return _clean(os.environ.get("MOSAIC_IMAGE_DIGEST"))


def get_import_path() -> str:
    """Return the path of the imported Mosaic package."""
    return str(Path(__file__).resolve())


def format_version_string(version: str) -> str:
    """Format a human-usable version string for CLI output."""
    sha = get_build_sha()
    return f"mosaic {version} ({sha})" if sha else f"mosaic {version}"


def log_runtime_build_info(version: str) -> None:
    """Log build/runtime identity at process startup."""
    parts = [f"version={version}"]

    sha = get_build_sha()
    if sha:
        parts.append(f"build_sha={sha}")

    image_tag = get_image_tag()
    if image_tag:
        parts.append(f"image_tag={image_tag}")

    image_digest = get_image_digest()
    if image_digest:
        parts.append(f"image_digest={image_digest}")

    parts.append(f"module_path={get_import_path()}")
    logger.info("Runtime build info: " + " | ".join(parts))


def _git_sha() -> str | None:
    """SHA of the source checkout, if running from one (e.g. the Space image,
    which copies .git, or a development checkout).

    Hugging Face Space repos hold deploy commits (same tree as a GitHub
    commit, different history; see scripts/deploy_hf_space.sh). Their
    ``Source-Commit:`` trailer names the GitHub commit, which is what results
    should cite; the deploy commit's own SHA is not on GitHub.
    """
    import re
    import subprocess

    def git(*args) -> str:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout

    try:
        match = re.search(
            r"^Source-Commit:\s*([0-9a-f]{40})\s*$",
            git("log", "-1", "--format=%B"),
            re.M,
        )
        return match.group(1) if match else _clean(git("rev-parse", "HEAD"))
    except Exception:  # pylint: disable=broad-except
        return None


def _package_info(name: str) -> dict | None:
    """Version and, for git installs, the exact commit of a dependency."""
    import importlib.metadata
    import json

    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    info = {"version": dist.version}
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        vcs = json.loads(direct_url).get("vcs_info") or {}
        if vcs.get("commit_id"):
            info["commit"] = vcs["commit_id"]
    return info


def get_provenance(paladin_weights: str | None = None) -> dict:
    """Everything needed to trace a result back to code, models and settings.

    Written next to CLI outputs (run_metadata.json) and into saved results.
    """
    from mosaic import __version__
    from mosaic.inference.data import DEFAULT_N_MAX_TILES, TILE_SUBSAMPLE_SEED
    from mosaic.model_versions import (
        MODEL_REPO,
        MODEL_REPO_REVISION,
        OPTIMUS_REPO,
        OPTIMUS_REVISION,
    )

    torch_info = _package_info("torch")
    provenance = {
        "mosaic_version": __version__,
        "mosaic_commit": get_build_sha() or _git_sha(),
        "image_tag": get_image_tag(),
        "image_digest": get_image_digest(),
        "mussel": _package_info("mussel-pathology"),
        "paladin": _package_info("paladin"),
        "torch": torch_info["version"] if torch_info else None,
        "models": {
            MODEL_REPO: MODEL_REPO_REVISION,
            OPTIMUS_REPO: OPTIMUS_REVISION,
        },
        "tile_subsample": {
            "max_tiles": DEFAULT_N_MAX_TILES,
            "seed": TILE_SUBSAMPLE_SEED,
        },
    }
    if paladin_weights is not None:
        provenance["paladin_weights"] = paladin_weights
    return provenance


def format_provenance(provenance: dict) -> str:
    """One-line summary for display under results."""
    commit = (provenance.get("mosaic_commit") or "unknown")[:7]
    models = provenance.get("models", {})
    model_rev = next(iter(models.values()), "") or ""
    return (
        f"Mosaic {provenance.get('mosaic_version')} ({commit}) · "
        f"models {model_rev[:7]} · "
        f"Mussel {(provenance.get('mussel') or {}).get('version', '?')}"
    )
