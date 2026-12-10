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


def _fake_cgroup(monkeypatch, tmp_path, files):
    real_open = open

    def fake_open(path, *a, **k):
        if path in files:
            target = tmp_path / str(path).replace("/", "_")
            target.write_text(files[path])
            return real_open(target, *a, **k)
        if str(path).startswith("/sys/fs/cgroup"):
            raise FileNotFoundError(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)


def test_container_limit_from_cgroup_v2(tmp_path, monkeypatch):
    _fake_cgroup(
        monkeypatch,
        tmp_path,
        {
            "/sys/fs/cgroup/memory.current": "8589934592",
            "/sys/fs/cgroup/memory.max": "17179869184",
            "/sys/fs/cgroup/memory.stat": "anon 2147483648\nfile 6442450944\n",
        },
    )
    mem = health.memory_status()
    assert mem["container_used_gb"] == 8.0 and mem["container_limit_gb"] == 16.0
    assert mem["container_anon_gb"] == 2.0  # page cache excluded


def test_cgroup_v2_without_limit(tmp_path, monkeypatch):
    _fake_cgroup(
        monkeypatch,
        tmp_path,
        {
            "/sys/fs/cgroup/memory.current": "1073741824",
            "/sys/fs/cgroup/memory.max": "max",
        },
    )
    mem = health.memory_status()
    assert mem["container_used_gb"] == 1.0 and "container_limit_gb" not in mem


def test_cgroup_v1_fallback(tmp_path, monkeypatch):
    _fake_cgroup(
        monkeypatch,
        tmp_path,
        {
            "/sys/fs/cgroup/memory/memory.usage_in_bytes": "4294967296",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(2**63 - 4096),
            "/sys/fs/cgroup/memory/memory.stat": "cache 1\nrss 1073741824\n",
        },
    )
    mem = health.memory_status()
    assert mem["container_used_gb"] == 4.0
    assert "container_limit_gb" not in mem  # v1 "unlimited" is a huge number
    assert mem["container_anon_gb"] == 1.0


@pytest.mark.real_telemetry
def test_an_unhealthy_state_is_recorded_in_telemetry(monkeypatch):
    """The daily report shows it; otherwise only the Space logs did."""
    from unittest.mock import MagicMock

    import mosaic.telemetry as telemetry
    from mosaic import health

    tracker = MagicMock()
    monkeypatch.setattr(telemetry.TelemetryTracker, "get_instance", lambda: tracker)
    health._reset_for_tests()
    try:
        health.mark_unhealthy("CUDA unusable after RuntimeError: device-side assert")
        health.mark_unhealthy("again")  # only the first transition is recorded
    finally:
        health._reset_for_tests()
    tracker.log_failure_event.assert_called_once_with(
        error_type="AppUnhealthy",
        error_message="CUDA unusable after RuntimeError: device-side assert",
        error_stage="health",
    )


def test_health_tests_do_not_record_real_telemetry(monkeypatch):
    """Without the real_telemetry marker, the recording is stubbed out."""
    from unittest.mock import MagicMock

    import mosaic.telemetry as telemetry
    from mosaic import health

    tracker = MagicMock()
    monkeypatch.setattr(telemetry.TelemetryTracker, "get_instance", lambda: tracker)
    health._reset_for_tests()
    try:
        health.mark_unhealthy("test")
    finally:
        health._reset_for_tests()
    tracker.log_failure_event.assert_not_called()
