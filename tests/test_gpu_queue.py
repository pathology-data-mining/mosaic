"""Tests for FIFO GPU admission with wait estimates."""

import threading
import time

import pytest

from mosaic.gpu_queue import GpuBusyError, GpuQueue, format_wait


def test_slot_limit_and_fifo_order():
    q = GpuQueue(slots=1)
    first = q.acquire()
    order, waits = [], []

    def worker(name):
        ticket = q.acquire(
            on_wait=lambda ahead, eta: waits.append((name, ahead)), poll_sec=0.01
        )
        order.append(name)
        q.release(ticket)

    threads = []
    for name in ("b", "c"):
        t = threading.Thread(target=worker, args=(name,))
        t.start()
        threads.append(t)
        time.sleep(0.05)  # b queues before c
    assert q.status()["waiting"] == 2
    q.release(first)
    for t in threads:
        t.join(timeout=5)
    assert order == ["b", "c"]
    # b waited behind the running job; c behind the running job and b
    assert ("b", 1) in waits and ("c", 2) in waits
    assert q.status() == {
        "slots": 1,
        "waiting": 0,
        "running": [],
        "typical_job_sec": q.status()["typical_job_sec"],
    }


def test_free_slot_is_taken_without_waiting():
    q = GpuQueue(slots=2)
    calls = []
    a = q.acquire(on_wait=lambda *x: calls.append(x))
    b = q.acquire(on_wait=lambda *x: calls.append(x))
    assert calls == [] and len(q.status()["running"]) == 2
    q.release(a)
    q.release(b)


def test_rejects_when_too_many_waiting():
    q = GpuQueue(slots=1, max_waiting=0)
    with pytest.raises(GpuBusyError, match="busy"):
        q.acquire()


def test_cancelled_waiter_leaves_the_queue():
    q = GpuQueue(slots=1)
    held = q.acquire()

    def boom(ahead, eta):
        raise KeyboardInterrupt  # e.g. the request was cancelled

    with pytest.raises(KeyboardInterrupt):
        q.acquire(on_wait=boom)
    assert q.status()["waiting"] == 0
    q.release(held)
    q.release(q.acquire())  # next caller is not blocked by the ghost ticket


def test_touch_resets_idle_time(monkeypatch):
    q = GpuQueue(slots=1)
    clock = [1000.0]
    monkeypatch.setattr("mosaic.gpu_queue.time.monotonic", lambda: clock[0])
    t = q.acquire()
    clock[0] += 600
    assert q.status()["running"][0]["idle_sec"] == 600
    q.touch(t)
    assert q.status()["running"][0] == {"age_sec": 600, "idle_sec": 0}
    q.release(t)
    assert q.status()["typical_job_sec"] == 600  # learned from the finished job


def test_format_wait():
    assert "1 analysis ahead" in format_wait(1, 30)
    assert "3 analyses ahead" in format_wait(3, 1800) and "about 30 min" in format_wait(
        3, 1800
    )


def test_one_ticket_per_owner():
    q = GpuQueue(slots=1)
    t = q.acquire(owner="alice")
    with pytest.raises(GpuBusyError, match="already have an analysis"):
        q.acquire(owner="alice")
    other = threading.Thread(target=lambda: q.release(q.acquire(owner="bob")))
    other.start()
    q.release(t)
    other.join(timeout=5)
    q.release(q.acquire(owner="alice"))  # free again after release
