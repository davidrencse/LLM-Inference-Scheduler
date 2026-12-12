from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import httpx
import pytest

from scheduler.api.analyzer import HFChatTokenizer
from scheduler.core.types import EventKind, Lease, LeaseKey, Outcome, Request, SLOClass
from scheduler.workers.vllm import VllmAdapter, VllmConfig

URL = os.environ.get("VLLM_URL", "")
MODEL = os.environ.get("VLLM_MODEL", "qwen2.5-0.5b")
TOKENIZER = os.environ.get("VLLM_TOKENIZER", "")
TOKEN = os.environ.get("VLLM_SHIM_TOKEN", "shim-token")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not URL, reason="VLLM_URL is not set")]
SLO = SLOClass("c", 10, 1, 60)
CHATS = [
    [{"role": "user", "content": "Hello"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "naïve 你好 🙂\n\n  tabs\t"}],
    [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b <|im_end|>"},
        {"role": "user", "content": " c "},
    ],
]


class Engine:
    def __init__(self) -> None:
        self.incarnation = time.time_ns() // 1_000_000
        self.adapter = VllmAdapter(
            VllmConfig("r0", URL, MODEL, "pinned", shim_token=TOKEN), salt_for=lambda g: f"salt-{g}"
        )

    def job(self, tokens, cap=16, group=None, **sampling):
        rid, now = uuid.uuid4().hex, time.monotonic()
        sampling = {"temperature": 0.0, "ignore_eos": True, **sampling}
        request = Request(
            rid, "t", now, now + 60, "pinned", tuple(tokens), cap, cap, (), SLO, group or rid, sampling
        )
        return request, Lease(LeaseKey(rid, 1), "r0", self.incarnation, 1.0, now, now + 60)

    async def run(self, *a, **kw):
        request, lease = self.job(*a, **kw)
        return [i async for i in self.adapter.dispatch(request, lease)]


@pytest.fixture
async def engine():
    e = Engine()
    assert (await e.adapter.drain(e.incarnation, 0)).proven
    yield e
    await e.adapter.aclose()


async def test_identity_and_metrics_schema(engine):
    t = await engine.adapter.poll_metrics()
    assert t.model_config_id == "pinned" and t.boot_id
    for value in (t.running, t.waiting, t.kv_utilization, t.preemptions_total, t.prefix_hits_total):
        assert value is not None


@pytest.mark.parametrize("chat", CHATS)
async def test_canonical_tokens_match_the_engine(engine, chat):
    ours = HFChatTokenizer(Path(TOKENIZER)).encode_chat(chat)
    async with httpx.AsyncClient(base_url=URL) as c:
        rid = uuid.uuid4().hex
        headers = {
            "x-sched-token": TOKEN,
            "x-sched-request-id": rid,
            "x-sched-attempt": "1",
            "x-sched-incarnation": str(engine.incarnation),
        }
        r = await c.post(
            "/tokenize",
            json={"model": MODEL, "messages": chat, "add_generation_prompt": True},
            headers=headers,
        )
    assert r.status_code == 200, r.text
    assert tuple(r.json()["tokens"]) == ours


async def test_token_ids_match_usage(engine):
    items = await engine.run(range(100, 150), cap=32)
    tokens = [i for i in items if i.event.kind is EventKind.TOKENS]
    end = items[-1].event
    assert end.kind is EventKind.TERMINAL and end.outcome is Outcome.OUTPUT_CAP
    assert all(i.count_verified for i in tokens)
    assert sum(i.event.tokens for i in tokens) == end.completion_tokens == 32
    assert end.prompt_tokens == 50 and end.cached_tokens == 0


async def test_eos_is_counted_in_token_ids(engine):
    prompt = HFChatTokenizer(Path(TOKENIZER)).encode_chat([{"role": "user", "content": "Say only: ok"}])
    items = await engine.run(prompt, cap=64, ignore_eos=False)
    end = items[-1].event
    assert end.outcome is Outcome.NATURAL
    assert sum(i.event.tokens for i in items) == end.completion_tokens


async def test_stop_string_accounting(engine):
    prompt = HFChatTokenizer(Path(TOKENIZER)).encode_chat(
        [{"role": "user", "content": "Count: 1, 2, 3, 4, 5, 6, 7, 8"}]
    )
    items = await engine.run(prompt, cap=64, ignore_eos=False, stop=["4"])
    end = items[-1].event
    assert end.outcome is Outcome.NATURAL and "4" not in "".join(i.text for i in items)
    assert sum(i.event.tokens for i in items) == end.completion_tokens


@pytest.mark.parametrize(
    ("length", "expected"), [(15, 0), (16, 0), (17, 16), (32, 16), (33, 32), (48, 32), (128, 112)]
)
async def test_full_block_boundary(engine, length, expected):
    base = uuid.uuid4().int % 20_000
    tokens, group = [base + i for i in range(length)], uuid.uuid4().hex
    assert (await engine.run(tokens, 1, group))[-1].event.cached_tokens == 0
    assert (await engine.run(tokens, 1, group))[-1].event.cached_tokens == expected


async def test_cache_salt_isolates_trust_groups(engine):
    tokens = [uuid.uuid4().int % 20_000 + i for i in range(200)]
    first, second = uuid.uuid4().hex, uuid.uuid4().hex
    await engine.run(tokens, 1, first)
    assert (await engine.run(tokens, 1, second))[-1].event.cached_tokens == 0
    assert (await engine.run(tokens, 1, first))[-1].event.cached_tokens > 0


async def idle(engine, timeout=5.0) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        t = await engine.adapter.poll_metrics()
        if t.running == t.waiting == 0:
            return time.monotonic() - start
        await asyncio.sleep(0.05)
    raise AssertionError("engine gauges never returned to idle")


async def generated_total() -> float:
    async with httpx.AsyncClient(base_url=URL) as c:
        text = (await c.get("/metrics")).text
    return sum(
        float(line.split()[-1]) for line in text.splitlines() if line.startswith("vllm:generation_tokens_total")
    )


async def test_cancel_is_confirmed_and_execution_stops(engine):
    request, lease = engine.job(range(100, 200), cap=3000)
    seen = asyncio.Event()

    async def read():
        out = []
        async for item in engine.adapter.dispatch(request, lease):
            out.append(item)
            if len(out) > 5:
                seen.set()
        return out

    task = asyncio.create_task(read())
    await seen.wait()
    started = time.monotonic()
    assert await engine.adapter.cancel(lease) is True
    assert time.monotonic() - started < 1.0
    items = await task
    assert items[-1].event.kind is EventKind.AMBIGUOUS
    await idle(engine)
    before = await generated_total()
    await asyncio.sleep(0.5)
    assert await generated_total() == before


@pytest.mark.parametrize("delay", [0.0, 0.002, 0.005, 0.01, 0.03])
async def test_cancel_races_leave_no_orphan(engine, delay):
    jobs = [engine.job(range(100, 400), cap=3000) for _ in range(4)]

    async def read(job):
        return [i async for i in engine.adapter.dispatch(*job)]

    tasks = [asyncio.create_task(read(j)) for j in jobs]
    await asyncio.sleep(delay)
    confirmed = await asyncio.gather(*(engine.adapter.cancel(lease) for _, lease in jobs))
    assert confirmed == [True] * 4
    await asyncio.gather(*tasks)
    await idle(engine)
    before = await generated_total()
    await asyncio.sleep(0.3)
    assert await generated_total() == before


async def test_fence_drains_old_work_and_rejects_late_sends(engine):
    request, lease = engine.job(range(100, 200), cap=3000)

    async def read():
        return [i async for i in engine.adapter.dispatch(request, lease)]

    task = asyncio.create_task(read())
    await asyncio.sleep(0.3)
    proof = await engine.adapter.drain(engine.incarnation + 1, 0.0)
    assert proof.proven
    await task
    await idle(engine)
    late = await engine.run(range(10), 1)
    assert late[-1].event.kind is EventKind.UNSENT


async def test_disconnect_alone_stops_the_engine(engine):
    request, lease = engine.job(range(100, 200), cap=3000)
    stream = engine.adapter.dispatch(request, lease)
    async for item in stream:
        if item.event.kind is EventKind.TOKENS:
            break
    await stream.aclose()
    assert await idle(engine) < 2.0


async def test_concurrent_streams_do_not_coalesce_much(engine):
    runs = await asyncio.gather(*(engine.run(range(i, i + 200), 64) for i in range(1, 17)))
    counts = [i.event.tokens for r in runs for i in r if i.event.kind is EventKind.TOKENS]
    assert sum(counts) == 16 * 64
    print(json.dumps({"frames": len(counts), "coalesced_share": 1 - len(counts) / sum(counts)}))
    assert len(counts) > 0.5 * sum(counts)
