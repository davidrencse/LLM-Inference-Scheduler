from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from typing import Any

import msgspec
import zmq

from scheduler.cache.residency import ResidencyTracker

log = logging.getLogger("scheduler")

END_OF_REPLAY = (-1).to_bytes(8, "big", signed=True)
Batch = tuple[int, list[dict[str, Any]]]


def decode_batch(seq: bytes, payload: bytes) -> Batch:
    number = int.from_bytes(seq, "big")
    try:
        events = msgspec.msgpack.decode(payload)[1]
        if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
            raise ValueError("unexpected batch layout")
    except (msgspec.DecodeError, IndexError, KeyError, TypeError, ValueError):
        return number, [{"type": "Malformed"}]
    return number, events


class CacheEventSubscriber:
    def __init__(
        self,
        tracker: ResidencyTracker,
        replica_id: str,
        endpoint: str,
        replay_endpoint: str | None = None,
        *,
        replay_timeout: float = 2.0,
        max_backoff: float = 30.0,
    ) -> None:
        self._tracker, self._replica = tracker, replica_id
        self._endpoint, self._replay_endpoint = endpoint, replay_endpoint
        self._replay_timeout, self._max_backoff = replay_timeout, max_backoff
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        tracker.track(replica_id)

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._run, name=f"kv-events:{self._replica}", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 5.0)
        self._tracker.forget(self._replica)

    def _run(self) -> None:
        context = zmq.Context()
        live = context.socket(zmq.SUB)
        live.setsockopt(zmq.LINGER, 0)
        live.setsockopt(zmq.SUBSCRIBE, b"")
        live.connect(self._endpoint)
        retry_at, backoff = time.monotonic(), 0.25
        try:
            while not self._stopping.is_set():
                if self._tracker.known(self._replica):
                    backoff = 0.25
                elif self._replay_endpoint and time.monotonic() >= retry_at:
                    self._deliver(self._replay(context, self._replay_endpoint))
                    retry_at = time.monotonic() + backoff
                    backoff = min(self._max_backoff, backoff * 2)
                if live.poll(100):
                    self._deliver(self._read_live(live))
        except Exception:
            log.exception("cache event subscriber for %s stopped", self._replica)
            self._call(self._tracker.forget, self._replica)
        finally:
            live.close()
            context.term()

    @staticmethod
    def _read_live(live: zmq.Socket[bytes]) -> list[Batch]:
        batches: list[Batch] = []
        while len(batches) < 256 and live.poll(0):
            frames = live.recv_multipart()
            if len(frames) == 3:
                batches.append(decode_batch(frames[1], frames[2]))
        return batches

    def _replay(self, context: zmq.Context[zmq.Socket[bytes]], endpoint: str) -> list[Batch]:
        socket = context.socket(zmq.DEALER)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVHWM, 0)
        socket.connect(endpoint)
        batches: list[Batch] = []
        deadline = time.monotonic() + self._replay_timeout
        try:
            socket.send_multipart([b"", (0).to_bytes(8, "big")])
            while not self._stopping.is_set() and time.monotonic() < deadline:
                if not socket.poll(50):
                    continue
                frames = socket.recv_multipart()
                if len(frames) != 4:
                    return []
                if frames[2] == END_OF_REPLAY:
                    return batches if batches and batches[0][0] == 0 else []
                batches.append(decode_batch(frames[2], frames[3]))
            return []
        finally:
            socket.close()

    def _deliver(self, batches: list[Batch]) -> None:
        if batches:
            self._call(self._apply, batches)

    def _apply(self, batches: list[Batch]) -> None:
        for seq, events in batches:
            self._tracker.apply(self._replica, seq, events)

    def _call(self, fn: Any, *args: Any) -> None:
        assert self._loop is not None
        done: concurrent.futures.Future[None] = concurrent.futures.Future()

        def run() -> None:
            try:
                fn(*args)
            finally:
                done.set_result(None)

        try:
            self._loop.call_soon_threadsafe(run)
        except RuntimeError:
            self._stopping.set()
            return
        while not self._stopping.is_set():
            try:
                done.result(timeout=0.1)
                return
            except concurrent.futures.TimeoutError:
                continue
