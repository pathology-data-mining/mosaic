"""The lightweight HF Space probe: checks and alert state machine."""

import json
import os
import sys
import time
import urllib.error
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_space_probe as probe  # noqa: E402


def _args(tmp_path, **kw):
    base = dict(
        space="o/s",
        url="https://s",
        max_job_minutes=100,
        e2e_dir=None,
        e2e_max_age_days=4,
    )
    base.update(kw)
    return Namespace(**base)


def _responses(runtime, health):
    def get(url, token=None, timeout=20):
        if url.endswith("/runtime"):
            if isinstance(runtime, Exception):
                raise runtime
            return 200, runtime
        if isinstance(health, Exception):
            raise health
        return 200, health

    return get


HEALTHY = {
    "status": "ok",
    "mosaic_commit": "abcdef123",
    "gpu": {"running": [], "waiting": 0},
}


def test_a_healthy_space_has_no_problems(tmp_path):
    with patch.object(
        probe, "_get_json", _responses({"stage": "RUNNING", "sha": "x"}, HEALTHY)
    ):
        problems, facts = probe.check(_args(tmp_path), None)
    assert problems == {} and facts["commit"] == "abcdef1"


def test_each_failure_is_named(tmp_path):
    cases = [
        (
            {"stage": "RUNTIME_ERROR", "errorMessage": "OOM"},
            HEALTHY,
            "stage",
            "RUNTIME_ERROR",
        ),
        ({"stage": "APP_STARTING"}, HEALTHY, "starting", "APP_STARTING"),
        (
            {"stage": "RUNNING"},
            {**HEALTHY, "status": "unhealthy", "reason": "CUDA"},
            "unhealthy",
            "CUDA",
        ),
        (
            {"stage": "RUNNING"},
            {**HEALTHY, "gpu": {"running": [{"age_sec": 7200}], "waiting": 2}},
            "long_job",
            "120 min",
        ),
        (
            {"stage": "RUNNING"},
            urllib.error.URLError("timed out"),
            "healthz",
            "unreachable",
        ),
        (urllib.error.URLError("dns"), HEALTHY, "hf_api", "unreachable"),
    ]
    for runtime, health, key, text in cases:
        with patch.object(probe, "_get_json", _responses(runtime, health)):
            problems, _ = probe.check(_args(tmp_path), None)
        assert key in problems and text in problems[key], (key, problems)


def test_a_stale_e2e_report_is_a_problem(tmp_path):
    run = tmp_path / "e2e" / "20261201T140003Z"
    run.mkdir(parents=True)
    (run / "report.json").write_text("{}")
    old = time.time() - 6 * 86400
    os.utime(run / "report.json", (old, old))
    with patch.object(probe, "_get_json", _responses({"stage": "RUNNING"}, HEALTHY)):
        problems, facts = probe.check(
            _args(tmp_path, e2e_dir=str(tmp_path / "e2e")), None
        )
    assert "e2e_stale" in problems and facts["e2e_age_days"] >= 6


def test_alerts_after_confirm_runs_once_then_recovery_once():
    state = {}
    problem = {"healthz": "/healthz unreachable"}
    assert probe.update_state(state, problem, {}, confirm=3) == []
    assert probe.update_state(state, problem, {}, confirm=3) == []
    assert probe.update_state(state, problem, {}, confirm=3) == [
        ("ALERT", "/healthz unreachable")
    ]
    assert probe.update_state(state, problem, {}, confirm=3) == []  # not repeated
    assert probe.update_state(state, {}, {}, confirm=3) == [
        ("RECOVERED", "Cleared: /healthz unreachable")
    ]
    assert probe.update_state(state, {}, {}, confirm=3) == []


def test_a_blip_shorter_than_confirm_is_not_reported():
    state = {}
    probe.update_state(state, {"starting": "Space has been BUILDING"}, {}, confirm=3)
    assert probe.update_state(state, {}, {}, confirm=3) == []


def test_a_new_deploy_is_reported_once():
    state = {}
    assert probe.update_state(state, {}, {"commit": "aaaaaaa"}, confirm=3) == []
    assert probe.update_state(state, {}, {"commit": "bbbbbbb"}, confirm=3) == [
        ("DEPLOYED", "Now running bbbbbbb (was aaaaaaa)")
    ]
    assert probe.update_state(state, {}, {"commit": "bbbbbbb"}, confirm=3) == []


def test_main_emails_through_sendmail(tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {"problems": {"healthz": {"count": 2, "alerted": False, "message": "x"}}}
        )
    )
    sent = []
    with (
        patch.object(
            probe,
            "_get_json",
            _responses({"stage": "RUNNING"}, urllib.error.URLError("down")),
        ),
        patch.object(
            probe.subprocess,
            "run",
            side_effect=lambda cmd, input, check: sent.append((cmd, input)),
        ),
    ):
        probe.main(["--email", "me@x.org", "--state-file", str(state_file)])
    ((cmd, message),) = sent
    assert cmd[0] == "/usr/sbin/sendmail"
    assert b"Subject: [mosaic-probe] ALERT: /healthz unreachable" in message
    assert json.loads(state_file.read_text())["problems"]["healthz"]["alerted"] is True
