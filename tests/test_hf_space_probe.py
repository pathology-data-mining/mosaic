"""The lightweight HF Space probe: checks and alert state machine."""

import io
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


def _args(**kw):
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
        value = runtime if url.endswith("/runtime") else health
        if isinstance(value, Exception):
            raise value
        return 200, value

    return get


def _http_error(code, body=b""):
    return urllib.error.HTTPError("https://s/healthz", code, "x", {}, io.BytesIO(body))


HEALTHY = {
    "status": "ok",
    "mosaic_commit": "abcdef123",
    "gpu": {"running": [], "waiting": 0},
}


def _check(runtime, health, **kw):
    with patch.object(probe, "_get_json", _responses(runtime, health)):
        return probe.check(_args(**kw), None)


def test_a_healthy_space_has_no_problems():
    problems, facts = _check({"stage": "RUNNING", "sha": "x"}, HEALTHY)
    assert problems == {} and facts["commit"] == "abcdef1"


def test_each_failure_is_named():
    cases = [
        (
            {"stage": "RUNTIME_ERROR", "errorMessage": "OOM"},
            HEALTHY,
            "space_down",
            "RUNTIME_ERROR",
        ),
        ({"stage": "APP_STARTING"}, HEALTHY, "space_down", "APP_STARTING"),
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
        (_http_error(401), HEALTHY, "hf_api", "HF_TOKEN"),
        ({"stage": "RUNNING"}, None, "healthz", "unexpected body"),
    ]
    for runtime, health, key, text in cases:
        problems, _ = _check(runtime, health)
        assert key in problems and text in problems[key], (key, problems)


def test_an_unhealthy_app_answering_503_reports_its_reason():
    """/healthz answers 503 when unhealthy; the reason is in the body."""
    body = json.dumps(
        {
            "status": "unhealthy",
            "reason": "CUDA unusable after RuntimeError",
            "mosaic_commit": "abcdef123",
            "gpu": {"running": [{"age_sec": 7200}], "waiting": 0},
        }
    ).encode()
    problems, facts = _check({"stage": "RUNNING"}, _http_error(503, body))
    assert "CUDA unusable" in problems["unhealthy"]
    assert "long_job" in problems and facts["commit"] == "abcdef1"
    assert "healthz" not in problems


def test_a_stale_e2e_report_is_a_problem(tmp_path):
    run = tmp_path / "e2e" / "20261201T140003Z"
    run.mkdir(parents=True)
    (run / "report.json").write_text("{}")
    old = time.time() - 6 * 86400
    os.utime(run / "report.json", (old, old))
    problems, facts = _check(
        {"stage": "RUNNING"}, HEALTHY, e2e_dir=str(tmp_path / "e2e")
    )
    assert "e2e_stale" in problems and facts["e2e_age_days"] >= 6


def _messages(state, problems, facts=None):
    return probe.update_state(state, problems, facts or {}, confirm=3)[0]


def test_alerts_after_confirm_runs_once_then_recovers_after_clean_runs():
    state = {}
    problem = {"healthz": "/healthz unreachable"}
    assert _messages(state, problem) == []
    assert _messages(state, problem) == []
    assert _messages(state, problem) == [("ALERT", "/healthz unreachable")]
    assert _messages(state, problem) == []  # not repeated
    assert _messages(state, {}) == []  # one clean run is not a recovery
    assert _messages(state, {}) == []
    assert _messages(state, {}) == [("RECOVERED", "Cleared: /healthz unreachable")]
    assert _messages(state, {}) == [] and state["problems"] == {}


def test_a_flapping_crash_loop_still_alerts():
    """error, starting, ok, error: one problem, seen 3 of the last 6 runs."""
    state = {}
    runs = [
        {"space_down": "Space stage is RUNTIME_ERROR."},
        {"space_down": "Space has been APP_STARTING for a while"},
        {},
        {"space_down": "Space stage is RUNTIME_ERROR."},
    ]
    sent = [m for run in runs for m in _messages(state, run)]
    assert [kind for kind, _ in sent] == ["ALERT"]


def test_a_blip_shorter_than_confirm_is_not_reported():
    state = {}
    _messages(state, {"space_down": "Space has been BUILDING"})
    for _ in range(6):
        assert _messages(state, {}) == []
    assert state["problems"] == {}


def test_a_new_deploy_is_reported_once():
    state = {}
    assert _messages(state, {}, {"commit": "aaaaaaa"}) == []
    assert _messages(state, {}, {"commit": "bbbbbbb"}) == [
        ("DEPLOYED", "Now running bbbbbbb (was aaaaaaa)")
    ]
    assert _messages(state, {}, {"commit": "bbbbbbb"}) == []


def _run_main(tmp_path, state, runtime, health, sendmail):
    state_file = tmp_path / "state.json"
    if state is not None:
        state_file.write_text(state if isinstance(state, str) else json.dumps(state))
    with (
        patch.object(probe, "_get_json", _responses(runtime, health)),
        patch.object(probe.subprocess, "run", side_effect=sendmail),
    ):
        code = probe.main(["--email", "me@x.org", "--state-file", str(state_file)])
    return code, json.loads(state_file.read_text())


def _pending(key):
    return {
        "problems": {key: {"history": [True, True], "alerted": False, "message": "x"}}
    }


def test_main_emails_through_sendmail(tmp_path):
    sent = []
    code, state = _run_main(
        tmp_path,
        _pending("healthz"),
        {"stage": "RUNNING"},
        urllib.error.URLError("down"),
        lambda cmd, input, check: sent.append((cmd, input)),
    )
    ((cmd, message),) = sent
    assert code == 0 and cmd[0] == "/usr/sbin/sendmail"
    assert b"Subject: [mosaic-probe] ALERT: /healthz unreachable" in message
    assert state["problems"]["healthz"]["alerted"] is True


def test_a_multi_line_error_still_makes_a_valid_email(tmp_path):
    """HF errorMessage is often a multi-line traceback; headers can't hold it."""
    sent = []
    runtime = {
        "stage": "RUNTIME_ERROR",
        "errorMessage": "Exit code: 1.\nReason: Traceback\n  x",
    }
    code, _ = _run_main(
        tmp_path,
        _pending("space_down"),
        runtime,
        HEALTHY,
        lambda cmd, input, check: sent.append(input),
    )
    (message,) = sent
    assert code == 0
    assert (
        b"Subject: [mosaic-probe] ALERT: Space stage is RUNTIME_ERROR. Exit code: 1."
        in message
    )
    assert b"Reason: Traceback" in message  # the full text is in the body


def test_a_failed_send_alerts_again_next_run(tmp_path):
    def broken(cmd, input, check):
        raise OSError("sendmail missing")

    code, state = _run_main(
        tmp_path,
        _pending("healthz"),
        {"stage": "RUNNING"},
        urllib.error.URLError("down"),
        broken,
    )
    assert code == 1
    assert state["problems"]["healthz"]["alerted"] is False


def test_a_corrupt_state_file_is_ignored(tmp_path, capsys):
    code, state = _run_main(
        tmp_path, '{"problems": {', {"stage": "RUNNING"}, HEALTHY, lambda **kw: None
    )
    assert code == 0 and state["commit"] == "abcdef1"
    assert "Ignoring unreadable state file" in capsys.readouterr().err
