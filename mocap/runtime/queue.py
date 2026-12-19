"""Bounded queue with a close sentinel, shared by the video producer/consumer."""
from __future__ import annotations

import queue
import threading
from typing import Any

SENTINEL = object()


class BoundedQueue:
    """put() blocks when full (backpressure); iterations end at close()."""

    def __init__(self, maxsize: int):
        self.q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)

    def put(self, item: Any) -> None:
        self.q.put(item)

    def get(self) -> Any:
        return self.q.get()

    def close(self) -> None:
        self.q.put(SENTINEL)

    def close_on_error(self, exc: BaseException) -> None:
        """Deliver an exception to the consumer instead of a sentinel."""
        self.q.put(exc)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is SENTINEL:
                return
            if isinstance(item, BaseException):
                raise item
            yield item


def drain(gen, maxsize: int, stop: threading.Event | None = None,
          on_done=None) -> BoundedQueue:
    """Run `gen` in a daemon thread, pushing items into a bounded queue.

    The producer blocks when the queue is full, so at most `maxsize` items
    are ever in flight. Exceptions are forwarded to the consumer.
    """
    q = BoundedQueue(maxsize)

    def run():
        try:
            for item in gen:
                if stop is not None and stop.is_set():
                    break
                q.put(item)
            q.close()
        except BaseException as exc:  # noqa: BLE001 - forwarded to consumer
            q.close_on_error(exc)
        finally:
            if on_done is not None:
                on_done()

    threading.Thread(target=run, daemon=True, name="mocap-producer").start()
    return q
