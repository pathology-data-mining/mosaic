"""Tests for cooperative stop: cancel, disconnect, time limits, tqdm hook."""

import time

import gradio as gr
import pytest

from mosaic import run_control
from mosaic.run_control import AnalysisStopped, RunControl


def test_unstopped_run_passes_checks():
    rc = RunControl(max_run_sec=None, max_sample_sec=None)
    rc.check()


def test_cancel_stops_with_reason():
    rc = RunControl()
    rc.cancel()
    with pytest.raises(AnalysisStopped, match="cancelled"):
        rc.check()


def test_disconnected_browser_stops_run():
    rc = RunControl(alive=lambda: False)
    with pytest.raises(AnalysisStopped, match="disconnected"):
        rc.check()


def test_sample_limit_applies_only_on_gpu():
    rc = RunControl(max_run_sec=None, max_sample_sec=0.01)
    rc.start_sample()
    time.sleep(0.02)
    rc.check()  # cached-only work (no GPU) is never timed out
    rc.start_gpu()
    with pytest.raises(AnalysisStopped, match="limit for one sample"):
        rc.check()


def test_run_budget():
    rc = RunControl(max_run_sec=0.01, max_sample_sec=None)
    assert not rc.run_budget_exceeded()  # GPU not used yet
    rc.start_gpu()
    time.sleep(0.02)
    assert rc.run_budget_exceeded()


def test_stop_is_not_an_ordinary_exception():
    """Broad `except Exception` handlers in the pipeline must not swallow it."""
    with pytest.raises(AnalysisStopped):
        try:
            raise AnalysisStopped("x")
        except Exception:  # pylint: disable=broad-except
            pytest.fail("swallowed")


def test_cancel_session_reaches_registered_run():
    rc = RunControl()
    run_control.register(rc, "sess-1")
    try:
        assert run_control.cancel_session("sess-1")
        assert not run_control.cancel_session("other")
        with pytest.raises(AnalysisStopped):
            rc.check()
    finally:
        run_control.unregister(rc, "sess-1")
    assert not run_control.cancel_session("sess-1")


def test_tqdm_steps_check_the_owning_run(monkeypatch):
    """Gradio routes tqdm iteration through Progress.__next__."""
    import sys
    import types

    class FakeProgress:
        def __next__(self):
            return self

    monkeypatch.setitem(
        sys.modules, "gradio.helpers", types.SimpleNamespace(Progress=FakeProgress)
    )
    run_control.install_progress_hook()
    run_control.install_progress_hook()  # idempotent
    progress, other = FakeProgress(), FakeProgress()
    rc = RunControl()
    run_control.register(rc, None, progress)
    try:
        rc.cancel()
        with pytest.raises(AnalysisStopped):
            next(progress)
        assert next(other) is other  # unregistered progress is untouched
    finally:
        run_control.unregister(rc, None)
    assert next(progress) is progress


def test_hook_works_with_real_gradio_tqdm_tracking():
    """Guard against Gradio upgrades: run against the real (unmocked) Gradio,
    with tqdm iterated inside an event-like context."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import gradio as gr
        from functools import partial
        from gradio.context import LocalContext
        from tqdm import tqdm
        from mosaic import run_control
        from mosaic.run_control import AnalysisStopped, RunControl

        run_control.install_progress_hook()
        progress = gr.Progress(track_tqdm=True)

        class Q:
            def set_progress(self, *a, **k):
                pass

        class B:
            _queue = Q()

        LocalContext.blocks.set(B())
        LocalContext.event_id.set("e1")
        LocalContext.progress.set(progress)
        rc = RunControl()
        run_control.register(rc, None, progress)
        seen = 0
        try:
            for i in tqdm(range(100)):
                seen += 1
                if i == 3:
                    rc.cancel()
        except AnalysisStopped:
            print("STOPPED", seen)
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert "STOPPED 4" in out.stdout, out.stdout[-500:] + out.stderr[-2000:]


def test_cancel_reaches_every_run_of_a_session():
    old, new = RunControl(), RunControl()
    run_control.register(old, "sess-2")
    run_control.register(new, "sess-2")
    try:
        assert run_control.cancel_session("sess-2")
        for rc in (old, new):
            with pytest.raises(AnalysisStopped):
                rc.check()
    finally:
        run_control.unregister(old, "sess-2")
        run_control.unregister(new, "sess-2")
    assert not run_control.cancel_session("sess-2")


def test_failed_double_click_does_not_orphan_the_real_run():
    """Run B (double click) registers, is refused the GPU and unregisters;
    Cancel must still reach run A."""
    a, b = RunControl(), RunControl()
    run_control.register(a, "sess-3")
    run_control.register(b, "sess-3")
    run_control.unregister(b, "sess-3")
    try:
        assert run_control.cancel_session("sess-3")
        with pytest.raises(AnalysisStopped):
            a.check()
    finally:
        run_control.unregister(a, "sess-3")


def test_event_liveness_with_real_gradio_queue():
    """Guard against Gradio upgrades: a closed tab (clean_events) must read
    as 'not alive'."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import asyncio
        import gradio as gr
        from gradio.context import LocalContext
        from gradio.queueing import Event
        from mosaic import run_control

        with gr.Blocks() as demo:
            gr.Button().click(lambda: None)
        demo.queue()
        q = demo._queue
        fn = list(demo.fns.values())[0]

        def probe(session):
            ev = Event(session, fn, None, None)
            q.event_ids_to_events[ev._id] = ev
            q.active_jobs = [[ev]]
            LocalContext.blocks.set(demo)
            LocalContext.event_id.set(ev._id)
            return ev, run_control.gradio_event_alive()

        ev, alive = probe("tab")
        before = alive()
        asyncio.run(q.clean_events(session_hash="tab"))
        print("TAB", before, alive())

        ev, alive = probe("other")
        asyncio.run(q.clean_events(session_hash="tab"))
        print("OTHER", alive())  # another session's tab closing
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert "TAB True False" in out.stdout, out.stdout[-500:] + out.stderr[-2000:]
    assert "OTHER True" in out.stdout, out.stdout[-500:] + out.stderr[-2000:]
