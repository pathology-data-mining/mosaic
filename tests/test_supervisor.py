"""Tests for the restart-on-exit supervisor (child processes are faked)."""

from unittest.mock import MagicMock, patch

from mosaic import supervisor


def _children(codes):
    kids = []
    for code in codes:
        kid = MagicMock()
        kid.wait.return_value = code
        kids.append(kid)
    return kids


def test_restarts_until_clean_exit():
    kids = _children([75, 1, 0])
    with (
        patch.object(supervisor.subprocess, "Popen", side_effect=kids) as popen,
        patch.object(supervisor.time, "sleep"),
        patch.object(supervisor.signal, "signal"),
    ):
        assert supervisor.supervise(["--server-port", "7860"]) == 0
    assert popen.call_count == 3
    cmd = popen.call_args.args[0]
    assert cmd[1:4] == ["-m", "mosaic.gradio_app", "--server-port"]
    env = popen.call_args.kwargs["env"]
    assert env["MOSAIC_SUPERVISE"] == "0" and env["MOSAIC_SUPERVISED"] == "1"


def test_gives_up_after_repeated_crashes():
    kids = _children([1] * 10)
    with (
        patch.object(supervisor.subprocess, "Popen", side_effect=kids) as popen,
        patch.object(supervisor.time, "sleep"),
        patch.object(supervisor.signal, "signal"),
    ):
        assert supervisor.supervise([], max_restarts=2) == 1
    assert popen.call_count == 3
