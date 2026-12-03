"""Tests for unrecoverable-state detection and supervised restarts."""

from unittest.mock import patch

import pytest

from mosaic import health


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    health._reset_for_tests()
    monkeypatch.delenv("MOSAIC_SUPERVISED", raising=False)
    yield
    health._reset_for_tests()


def test_healthy_by_default():
    body, status = health.health_report({"running": []})
    assert status == 200 and body["status"] == "ok"


def test_wedged_analysis_marks_unhealthy():
    stuck = {"running": [{"age_sec": 7300, "idle_sec": 3700}]}
    assert health.check_wedged(stuck, wedged_sec=3600)
    body, status = health.health_report(stuck)
    assert status == 503 and "no progress" in body["reason"]


def test_progressing_analysis_is_fine():
    busy = {"running": [{"age_sec": 7300, "idle_sec": 30}]}
    assert not health.check_wedged(busy, wedged_sec=3600)
    assert health.health_report(busy)[1] == 200


def test_broken_cuda_after_error_marks_unhealthy():
    with patch.object(health, "cuda_usable", return_value=False):
        health.handle_analysis_error(
            RuntimeError("CUDA error: an illegal memory access")
        )
    body, status = health.health_report({})
    assert status == 503 and "illegal memory access" in body["reason"]


def test_ordinary_error_with_working_cuda_stays_healthy():
    with patch.object(health, "cuda_usable", return_value=True):
        health.handle_analysis_error(ValueError("bad slide"))
    assert health.health_report({})[1] == 200


def test_restart_only_when_supervised(monkeypatch):
    exits = []
    monkeypatch.setattr(health.os, "_exit", exits.append)
    health.request_restart(delay_sec=0)
    assert exits == []  # local run: report only, never kill the process

    monkeypatch.setenv("MOSAIC_SUPERVISED", "1")
    with patch.object(health.threading, "Thread") as thread:
        health.request_restart(delay_sec=0)
        thread.call_args.kwargs["target"]()
    assert exits == [health.RESTART_EXIT_CODE]


def test_cuda_usable_without_gpu():
    with patch("torch.cuda.is_available", return_value=False):
        assert health.cuda_usable()


def test_report_includes_memory():
    body, _ = health.health_report({})
    assert body["memory"]["rss_gb"] > 0 and body["memory"]["host_total_gb"] > 0


def test_container_limit_from_cgroup(tmp_path, monkeypatch):
    real_open = open

    files = {
        "/sys/fs/cgroup/memory.current": "8589934592",
        "/sys/fs/cgroup/memory.max": "17179869184",
    }

    def fake_open(path, *a, **k):
        if path in files:
            target = tmp_path / path.replace("/", "_")
            target.write_text(files[path])
            return real_open(target, *a, **k)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    mem = health.memory_status()
    assert mem["container_used_gb"] == 8.0 and mem["container_limit_gb"] == 16.0


def test_release_memory_is_safe_to_call():
    health.release_memory()  # gc + malloc_trim; no-op where glibc is absent
