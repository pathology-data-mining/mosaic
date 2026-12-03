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


def test_sigterm_while_child_starts_is_forwarded():
    handlers = {}
    kid = MagicMock()
    kid.wait.return_value = -15

    def popen(*args, **kwargs):
        handlers[supervisor.signal.SIGTERM](supervisor.signal.SIGTERM, None)
        return kid

    with (
        patch.object(supervisor.subprocess, "Popen", side_effect=popen) as p,
        patch.object(
            supervisor.signal,
            "signal",
            side_effect=lambda s, h: handlers.__setitem__(s, h),
        ),
    ):
        assert supervisor.supervise([]) == -15
    kid.send_signal.assert_called_once_with(supervisor.signal.SIGTERM)
    assert p.call_count == 1  # stopping: not restarted


def test_pid1_reaps_orphans_until_child_exits():
    kid = MagicMock(pid=100)
    statuses = iter([(555, 0), (556, 9), (100, 75 << 8)])  # two orphans, then child
    with patch.object(supervisor.os, "waitpid", side_effect=lambda *a: next(statuses)):
        assert supervisor._wait(kid, reap_orphans=True) == 75
    assert kid.returncode == 75
    kid.wait.assert_not_called()


def test_usage_error_is_not_restarted():
    kids = _children([2])  # argparse: bad flags
    with (
        patch.object(supervisor.subprocess, "Popen", side_effect=kids) as popen,
        patch.object(supervisor.time, "sleep"),
        patch.object(supervisor.signal, "signal"),
    ):
        assert supervisor.supervise(["--server", "x"]) == 2
    assert popen.call_count == 1


def test_pid1_wait_falls_back_when_child_already_reaped():
    """If Popen reaped the child first (e.g. poll() in the signal handler),
    waitpid(-1) raises ChildProcessError; fall back to Popen.wait()."""
    kid = MagicMock(pid=100)
    kid.wait.return_value = 75
    with patch.object(supervisor.os, "waitpid", side_effect=ChildProcessError):
        assert supervisor._wait(kid, reap_orphans=True) == 75
