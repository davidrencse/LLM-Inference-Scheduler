from __future__ import annotations

import asyncio
import json

import pytest

from tests.servers import BENCH, auth, body, stack


def frames(text: str) -> list:
    out = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    return [f if f == "[DONE]" else json.loads(f) for f in out]


def content(fs: list) -> str:
    return "".join(c["delta"].get("content", "") for f in fs if f != "[DONE]" for c in f.get("choices", []))


async def test_stream_end_to_end():
    async with stack(2) as s:
        r = await s.client.post(
            "/v1/chat/completions", json=body(stream_options={"include_usage": True}), headers=auth()
        )
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-request-id"]
        fs = frames(r.text)
        assert fs[-1] == "[DONE]"
        assert content(fs) == "".join(f"t{i} " for i in range(8))
        assert fs[-2]["usage"]["completion_tokens"] == 8
        assert fs[-3]["choices"][0]["finish_reason"] == "length"
        assert "sched" not in r.text
        assert len(s.core.ledger) == 0
        metrics = (await s.client.get("/metrics")).text
        assert 'sched_requests_total{slo_class="interactive",state="completed"} 1.0' in metrics
        assert r.headers["x-request-id"] not in metrics and "alice" not in metrics
        assert (await s.client.get("/readyz")).status_code == 200
        assert (await s.client.get("/healthz")).status_code == 200


async def test_benchmark_frames_count_token_ids():
    async with stack() as s:
        s.mocks[0].faults.update(coalesce=3, metadata_chunk=True)
        r = await s.client.post("/v1/chat/completions", json=body(cap=8), headers=BENCH)
        fs = [f for f in frames(r.text) if f != "[DONE]"]
        assert [f["sched"]["tokens"] for f in fs if "tokens" in f.get("sched", {})] == [3, 3, 2]
        assert fs[-1]["sched"]["completion_tokens"] == 8
        s.mocks[0].faults.update(no_ids=True)
        r = await s.client.post("/v1/chat/completions", json=body("other", cap=8), headers=BENCH)
        assert not any(f["sched"].get("verified", False) for f in frames(r.text)[:-1] if "sched" in f)


async def test_hidden_text_tokens_are_still_counted():
    async with stack() as s:
        s.mocks[0].faults.update(hidden_text=True)
        r = await s.client.post("/v1/chat/completions", json=body(cap=4), headers=BENCH)
        fs = frames(r.text)
        assert content(fs) == ""
        assert sum(f["sched"].get("tokens", 0) for f in fs[:-1] if "sched" in f) == 4


async def test_zero_and_one_token_outputs():
    async with stack() as s:
        s.mocks[0].faults.update(natural=0)
        r = await s.client.post("/v1/chat/completions", json=body(), headers=BENCH)
        fs = frames(r.text)
        assert r.status_code == 200 and fs[-1] == "[DONE]" and content(fs) == ""
        r = await s.client.post("/v1/chat/completions", json=body(cap=1, ignore_eos=True), headers=BENCH)
        assert content(frames(r.text)) == "t0 "


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"stream": False}, 400),
        ({"n": 2}, 400),
        ({"tools": []}, 400),
        ({"model": "other"}, 404),
        ({"max_completion_tokens": 0}, 400),
        ({"max_completion_tokens": 1999}, 400),
        ({"messages": []}, 400),
        ({"messages": [{"role": "tool", "content": "x"}]}, 400),
        ({"temperature": 3}, 400),
        ({"ignore_eos": True}, 400),
    ],
)
async def test_unsupported_input_is_rejected(change, status):
    async with stack() as s:
        r = await s.client.post("/v1/chat/completions", json=body("secret words") | change, headers=auth())
        assert r.status_code == status, r.text
        assert "secret words" not in r.text
        assert s.mocks[0].executed == []


async def test_auth_limits_and_quota():
    async with stack(server={"max_body_bytes": 2000}) as s:
        post = s.client.post
        assert (await post("/v1/chat/completions", json=body())).status_code == 401
        assert (await post("/v1/chat/completions", json=body("x " * 2000), headers=auth())).status_code == 413

        async def chunks():
            for _ in range(5):
                yield b"x" * 1000

        assert (await post("/v1/chat/completions", content=chunks(), headers=auth())).status_code == 413
        bad = auth(**{"x-benchmark-token": "nope"})
        assert (await post("/v1/chat/completions", json=body(), headers=bad)).status_code == 403
        wrong = auth(**{"x-slo-class": "gold"})
        assert (await post("/v1/chat/completions", json=body(), headers=wrong)).status_code == 403
        assert (await s.client.get("/admin/workers", headers=auth())).status_code == 403
        ok = await s.client.get("/admin/workers", headers={"authorization": "Bearer admin-token"})
        assert ok.json()["r0"]["state"] == "ready"


async def test_overload_is_rejected_quickly():
    async with stack(scheduler={"max_outstanding": 1, "max_queued": 2}) as s:
        s.mocks[0].faults.update(tpot=0.02)

        async def one(i: int) -> int:
            r = await s.client.post("/v1/chat/completions", json=body(f"q{i}"), headers=auth())
            return r.status_code

        codes = await asyncio.gather(*(one(i) for i in range(12)))
        assert codes.count(503) >= 8 and codes.count(200) >= 2
        assert len(s.core.ledger) == 0 and not s.core.clients


async def test_precommit_deadline_is_504_and_cleanup_is_confirmed():
    async with stack() as s:
        s.mocks[0].faults.update(ttft=5.0)
        r = await s.client.post("/v1/chat/completions", json=body(), headers=auth(**{"x-slo-class": "short"}))
        assert r.status_code == 504
        await s.until(lambda: len(s.core.ledger) == 0)
        assert s.mocks[0].running == {} and len(s.mocks[0].aborted) == 1
        assert s.core.workers["r0"].state == "ready"


async def test_postcommit_deadline_ends_in_band():
    async with stack() as s:
        s.mocks[0].faults.update(tpot=0.2)
        r = await s.client.post("/v1/chat/completions", json=body(), headers=auth(**{"x-slo-class": "short"}))
        fs = frames(r.text)
        assert r.status_code == 200 and fs[-1]["error"]["code"] == "deadline_exceeded"


async def test_disconnect_aborts_the_engine_request():
    async with stack() as s:
        s.mocks[0].faults.update(tpot=0.2)
        async with s.client.stream("POST", "/v1/chat/completions", json=body(), headers=auth()) as r:
            async for _ in r.aiter_lines():
                break
        await s.until(lambda: not s.core.clients and len(s.core.ledger) == 0)
        assert s.mocks[0].running == {} and s.core.workers["r0"].state == "ready"


async def test_disconnect_before_first_token():
    async with stack() as s:
        s.mocks[0].faults.update(ttft=5.0)
        task = asyncio.create_task(s.client.post("/v1/chat/completions", json=body(), headers=auth()))
        await s.until(lambda: s.mocks[0].running)
        task.cancel()
        await s.until(lambda: not s.core.clients and len(s.core.ledger) == 0)
        assert s.mocks[0].running == {}


async def test_prefix_affinity_and_tenant_isolation():
    async with stack(2, policy={"name": "hybrid"}) as s:
        shared = " ".join(f"w{i}" for i in range(200))
        cached = []
        for tenant in ("alice", "alice", "alice", "bob"):
            headers = auth(tenant, **{"x-benchmark-token": "bench-token"})
            r = await s.client.post("/v1/chat/completions", json=body(shared), headers=headers)
            cached.append(frames(r.text)[-2]["sched"]["cached_tokens"])
        assert cached == [0, 192, 192, 0]


async def test_trace_records_have_no_content(tmp_path):
    path = tmp_path / "trace.jsonl"
    async with stack(server={"trace_path": str(path)}) as s:
        r = await s.client.post("/v1/chat/completions", json=body("confidential"), headers=auth())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    lease = next(x for x in rows if x["kind"] == "lease")
    assert lease["generated"] == 8 and lease["ttft"] > 0 and lease["evidence_complete"]
    text = path.read_text()
    assert "confidential" not in text and "alice" not in text and r.headers["x-request-id"] not in text
