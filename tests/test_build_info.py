"""Tests for runtime build information helpers."""

from __future__ import annotations

from pathlib import Path

from mosaic import __version__
from mosaic.build_info import (
    format_version_string,
    get_build_sha,
    get_import_path,
    log_runtime_build_info,
)


def test_format_version_string_without_sha(monkeypatch):
    monkeypatch.delenv("MOSAIC_BUILD_SHA", raising=False)
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("SOURCE_COMMIT", raising=False)

    assert format_version_string(__version__) == f"mosaic {__version__}"


def test_format_version_string_with_sha(monkeypatch):
    monkeypatch.setenv("MOSAIC_BUILD_SHA", "abc1234")

    assert format_version_string(__version__) == f"mosaic {__version__} (abc1234)"


def test_get_build_sha_ignores_placeholder(monkeypatch):
    monkeypatch.setenv("MOSAIC_BUILD_SHA", "unknown")

    assert get_build_sha() is None


def test_get_import_path_points_to_repo_module():
    assert Path(get_import_path()).name == "build_info.py"


def test_log_runtime_build_info_emits_module_path(monkeypatch, mocker):
    monkeypatch.setenv("MOSAIC_BUILD_SHA", "abc1234")
    mock_info = mocker.patch("mosaic.build_info.logger.info")

    log_runtime_build_info(__version__)

    mock_info.assert_called_once()
    message = mock_info.call_args.args[0]
    assert "Runtime build info:" in message
    assert "build_sha=abc1234" in message
    assert "module_path=" in message


def test_provenance_records_code_models_and_settings():
    from mosaic.build_info import format_provenance, get_provenance
    from mosaic.model_versions import MODEL_REPO, MODEL_REPO_REVISION

    prov = get_provenance(paladin_weights="ats")
    assert prov["mosaic_version"]
    assert prov["models"][MODEL_REPO] == MODEL_REPO_REVISION
    assert prov["paladin_weights"] == "ats"
    assert prov["tile_subsample"]["seed"] == 0
    assert prov["mussel"]["version"]
    import json

    json.dumps(prov)  # must be serialisable for run_metadata.json
    assert MODEL_REPO_REVISION[:7] in format_provenance(prov)


def test_provenance_prefers_injected_build_sha(monkeypatch):
    from mosaic.build_info import get_provenance

    monkeypatch.setenv("MOSAIC_BUILD_SHA", "abc1234def")
    assert get_provenance()["mosaic_commit"] == "abc1234def"


def test_space_deploy_commit_reports_its_source_commit(tmp_path, monkeypatch):
    """Space repos hold deploy commits whose SHA is not on GitHub; results
    must cite the GitHub commit from the Source-Commit trailer."""
    import subprocess

    from mosaic import build_info

    src = "a" * 40
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        out = (
            f"deploy: aaaaaaa feat\n\nSource-Commit: {src}\n"
            if "log" in cmd
            else "f" * 40 + "\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert build_info._git_sha() == src


def test_plain_checkout_reports_head(monkeypatch):
    import subprocess

    from mosaic import build_info

    def fake_run(cmd, **kwargs):
        out = "fix: something\n" if "log" in cmd else "b" * 40 + "\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert build_info._git_sha() == "b" * 40
