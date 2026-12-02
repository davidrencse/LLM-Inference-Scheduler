from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from scheduler.cache.keys import max_reusable_tokens
from scheduler.workers.shim import SchedulerShim


@dataclass
class MockState:
    model: str = "mock"
    block_size: int = 16
    ttft: float = 0.01
    tpot: float = 0.002
    default_output: int = 16
    version: str = "0.33.0"
    faults: dict[str, Any] = field(default_factory=dict)
    running: dict[str, asyncio.Task[Any] | None] = field(default_factory=dict)
    aborted: list[str] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)
    cache: OrderedDict[tuple[str, tuple[int, ...]], None] = field(default_factory=OrderedDict)
    preemptions: int = 0
    phantom: int = 0
    healthy: bool = True


class MockEngineClient:
    def __init__(self, state: MockState) -> None:
        self._state = state

    async def abort(self, request_id: str | list[str]) -> None:
        for i in [request_id] if isinstance(request_id, str) else request_id:
            self._state.aborted.append(i)

    async def is_sleeping(self) -> bool:
        if self._state.faults.get("barrier_hang"):
            await asyncio.sleep(3600)
        return False

    async def reset_prefix_cache(self) -> bool:
        self._state.cache.clear()
        return True


def create_mock(state: MockState | None = None, *, shim: bool = True) -> FastAPI:
    s = state or MockState()
    app = FastAPI()
    app.state.mock = s
    app.state.engine_client = MockEngineClient(s)
    if shim:
        app.add_middleware(SchedulerShim)

    def lookup(tokens: list[int], salt: str) -> int:
        hit = 0
        for end in range(s.block_size, len(tokens) + 1, s.block_size):
            key = (salt, tuple(tokens[:end]))
            if key in s.cache:
                hit = end
            s.cache[key] = None
        while len(s.cache) > 20_000:
            s.cache.popitem(last=False)
        return min(hit, max_reusable_tokens(len(tokens), s.block_size))

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        body = await request.json()
        rid = body["request_id"]
        if s.faults.get("status"):
            return JSONResponse({"error": "injected"}, s.faults["status"])
        if body["model"] != s.model:
            return JSONResponse({"error": "model"}, 404)
        return StreamingResponse(generate(rid, body), media_type="text/event-stream")

    async def generate(rid: str, body: dict[str, Any]) -> AsyncIterator[str]:
        s.running[rid] = None
        s.executed.append(rid)
        try:
            prompt = body["prompt"]
            cached = lookup(prompt, body.get("cache_salt", ""))
            natural = s.faults.get("natural", s.default_output)
            target = body["max_tokens"] if body.get("ignore_eos") else min(natural, body["max_tokens"])
            finish = "length" if target == body["max_tokens"] else "stop"
            coalesce = s.faults.get("coalesce", 1)
            drop_after = s.faults.get("drop_after")
            await asyncio.sleep(s.faults.get("ttft", s.ttft))

            def chunk(ids: list[int] | None, text: str, reason: str | None = None) -> str:
                choice: dict[str, Any] = {"index": 0, "text": text, "finish_reason": reason}
                if ids is not None:
                    choice["token_ids"] = ids
                return f"data: {json.dumps({'id': rid, 'choices': [choice]})}\n\n"

            if s.faults.get("metadata_chunk"):
                yield chunk([], "")
            sent = 0
            while sent < target:
                n = min(coalesce, target - sent)
                ids = list(range(sent, sent + n))
                sent += n
                text = "".join(f"t{i} " for i in ids) if not s.faults.get("hidden_text") else ""
                last = sent >= target
                yield chunk(None if s.faults.get("no_ids") else ids, text, finish if last else None)
                if drop_after is not None and sent >= drop_after:
                    raise RuntimeError("injected stream failure")
                if not last:
                    await asyncio.sleep(s.faults.get("tpot", s.tpot))
            if target == 0:
                yield chunk([], "", "stop")
            if s.faults.get("no_terminal"):
                return
            usage = {
                "prompt_tokens": len(prompt),
                "completion_tokens": sent,
                "prompt_tokens_details": {"cached_tokens": cached} if cached else None,
            }
            yield f"data: {json.dumps({'id': rid, 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            s.running.pop(rid, None)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if s.healthy else 503)

    @app.get("/version")
    async def version() -> dict[str, str]:
        return {"version": s.version}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"data": [{"id": s.model}]}

    started = time.time()

    @app.get("/metrics")
    async def metrics() -> Response:
        if s.faults.get("no_metrics"):
            return PlainTextResponse("unavailable", 500)
        label = f'{{model_name="{s.model}"}}'
        return PlainTextResponse(
            f"process_start_time_seconds {started}\n"
            f"vllm:num_requests_running{label} {len(s.running) + s.phantom}\n"
            f"vllm:num_requests_waiting{label} 0\n"
            f"vllm:kv_cache_usage_perc{label} 0.1\n"
            f"vllm:num_preemptions_total{label} {s.preemptions}\n"
        )

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default="mock")
    p.add_argument("--ttft", type=float, default=0.02)
    p.add_argument("--tpot", type=float, default=0.005)
    p.add_argument("--no-shim", action="store_true")
    a = p.parse_args()
    if not a.no_shim and not os.environ.get("SCHED_SHIM_TOKEN"):
        p.error("SCHED_SHIM_TOKEN must be set")
    state = MockState(model=a.model, ttft=a.ttft, tpot=a.tpot)
    uvicorn.run(create_mock(state, shim=not a.no_shim), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
