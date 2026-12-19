from __future__ import annotations

import threading
import time

import pytest

from mocap.errors import MemoryLimitError
from mocap.runtime.memory_guard import MemoryGuard
from mocap.runtime.queue import drain


def test_memory_guard_raises_over_limit():
    g = MemoryGuard(limit_mb=1)
    g.limit_mb = 0.0001
    with pytest.raises(MemoryLimitError) as exc:
        g.check()
    assert "MB" in str(exc.value)


def test_memory_guard_tick_checks_periodically(monkeypatch):
    g = MemoryGuard(limit_mb=1e12, check_every=5)
    calls = []
    monkeypatch.setattr("mocap.runtime.memory_guard.memory.current_mb", lambda: calls.append(1) or 10.0)
    for _ in range(9):
        g.tick()
    assert len(calls) == 1
    g.tick()
    assert len(calls) == 2


def test_drain_bounds_items_in_flight():
    produced = {"n": 0}

    def gen():
        for i in range(50):
            produced["n"] += 1
            yield i

    q = drain(gen(), maxsize=3)
    time.sleep(0.2)
    # 3 in the queue + 1 handed to the producer's blocked put() + 1 yielded
    assert q.q.qsize() <= 3
    assert produced["n"] <= 4
    assert list(q) == list(range(50))


def test_drain_forwards_exceptions():
    def gen():
        yield 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        list(drain(gen(), maxsize=2))


def test_drain_stops_on_stop_event():
    stop = threading.Event()
    stop.set()
    q = drain(iter(range(10)), maxsize=2, stop=stop)
    assert len(list(q)) <= 2
