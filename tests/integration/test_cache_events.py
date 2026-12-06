from __future__ import annotations

import asyncio
import threading

import msgspec
import zmq

from scheduler.cache.residency import ResidencyTracker
from scheduler.workers.events import END_OF_REPLAY, CacheEventSubscriber
from tests.servers import BENCH, body, free_port, stack
from tests.unit.test_residency import KEYER, SALT, SCOPES, TOKENS, matched, stored


class Publisher:
    def __init__(self, live: int, replay: int, keep: int = 1000) -> None:
        self.context = zmq.Context()
        self.pub = self.context.socket(zmq.PUB)
        self.pub.bind(f"tcp://127.0.0.1:{live}")
        self.router = self.context.socket(zmq.ROUTER)
        self.router.bind(f"tcp://127.0.0.1:{replay}")
        self.buffer: list[tuple[int, bytes]] = []
        self.keep, self.seq, self.replays = keep, 0, 0
        self.running = True
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while self.running:
            if self.router.poll(20):
                client, _, start = self.router.recv_multipart()
                self.replays += 1
                for seq, payload in list(self.buffer):
                    if seq >= int.from_bytes(start, "big"):
                        self.router.send_multipart([client, b"", b"", seq.to_bytes(8, "big"), payload])
                self.router.send_multipart([client, b"", b"", END_OF_REPLAY, b""])

    def publish(self, *events, lose: bool = False) -> None:
        payload = msgspec.msgpack.encode([0.0, list(events), 0])
        self.buffer = [*self.buffer, (self.seq, payload)][-self.keep :]
        if not lose:
            self.pub.send_multipart([b"", self.seq.to_bytes(8, "big"), payload])
        self.seq += 1

    def close(self) -> None:
        self.running = False
        self.thread.join()
        self.pub.close(linger=0)
        self.router.close(linger=0)
        self.context.term()


async def until(predicate, timeout=6.0):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.02)


def make_tracker():
    return ResidencyTracker(KEYER, {SALT[g]: KEYER.root(s) for g, s in SCOPES.items()})


async def test_replay_live_loss_and_resync():
    live, replay = free_port(), free_port()
    publisher, tracker = Publisher(live, replay), make_tracker()
    publisher.publish(stored([b"a"], TOKENS[:4]))
    sub = CacheEventSubscriber(tracker, "r", f"tcp://127.0.0.1:{live}", f"tcp://127.0.0.1:{replay}")
    sub.start()
    try:
        await until(lambda: tracker.known("r") and matched(tracker) == 1)
        publisher.publish(stored([b"b"], TOKENS[4:8], parent=b"a"))
        await until(lambda: matched(tracker) == 2)
        before = publisher.replays
        publisher.publish(stored([b"c"], TOKENS[8:12], parent=b"b"), lose=True)
        publisher.publish(stored([b"d"], TOKENS[12:16], parent=b"c"))
        await until(lambda: tracker.known("r") and matched(tracker) == 4)
        assert publisher.replays > before
    finally:
        await sub.stop()
        publisher.close()
    assert not tracker.known("r")


async def test_truncated_replay_stays_unknown():
    live, replay = free_port(), free_port()
    publisher, tracker = Publisher(live, replay, keep=1), make_tracker()
    for _ in range(3):
        publisher.publish()
    sub = CacheEventSubscriber(tracker, "r", f"tcp://127.0.0.1:{live}", f"tcp://127.0.0.1:{replay}")
    sub.start()
    try:
        await until(lambda: publisher.replays >= 2)
        assert not tracker.known("r")
        publisher.publish({"type": "AllBlocksCleared"})
        await until(lambda: tracker.known("r"))
    finally:
        await sub.stop()
        publisher.close()


async def test_silent_endpoint_does_not_block_start_or_stop():
    tracker = make_tracker()
    ports = [f"tcp://127.0.0.1:{free_port()}" for _ in range(2)]
    sub = CacheEventSubscriber(tracker, "r", *ports)
    sub.start()
    await asyncio.sleep(0.3)
    async with asyncio.timeout(3):
        await sub.stop()


async def test_gateway_uses_exact_state():
    live, replay = free_port(), free_port()
    publisher = Publisher(live, replay)
    publisher.publish()
    over = {"events_endpoint": f"tcp://127.0.0.1:{live}", "replay_endpoint": f"tcp://127.0.0.1:{replay}"}
    try:
        async with stack(replica=over, policy={"name": "hybrid"}) as s:
            tracker = s.core.index.residency
            await until(lambda: tracker.known("r0"))
            for _ in range(2):
                r = await s.client.post("/v1/chat/completions", json=body("w " * 40), headers=BENCH)
                assert r.status_code == 200
            metrics = (await s.client.get("/metrics")).text
            assert 'sched_residency_known{replica="r0"} 1.0' in metrics
            assert "sched_hint_tokens_total 0.0" in metrics
    finally:
        publisher.close()
