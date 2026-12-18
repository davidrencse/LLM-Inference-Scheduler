from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import httpx

from workloads.generators import TraceItem, to_text
from workloads.results import ClientResult


@dataclass(frozen=True)
class LiveTarget:
    url: str
    model: str
    api_keys: Mapping[str, str]
    benchmark_token: str
    fixed_length: bool = False
    temperature: float = 0.0
    timeout: float = 120.0


async def replay(target: LiveTarget, trace: Sequence[TraceItem], *, seed: int) -> list[ClientResult]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100, keepalive_expiry=2.0)
    async with httpx.AsyncClient(base_url=target.url, timeout=target.timeout, limits=limits) as client:
        start = time.perf_counter() + 0.2
        tasks = []
        for item in trace:
            delay = start + item.planned_at - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_one(client, target, item, start, seed)))
        return list(await asyncio.gather(*tasks))


async def _one(
    client: httpx.AsyncClient, target: LiveTarget, item: TraceItem, start: float, seed: int
) -> ClientResult:
    cap = min(item.output_cap, item.true_output) if target.fixed_length else item.output_cap
    body = {
        "model": target.model,
        "messages": [{"role": "user", "content": to_text(item.tokens)}],
        "max_completion_tokens": cap,
        "temperature": target.temperature,
        "seed": seed + item.index,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": target.fixed_length,
    }
    headers = {
        "authorization": f"Bearer {target.api_keys[item.tenant_id]}",
        "x-benchmark-token": target.benchmark_token,
        "x-slo-class": item.slo_class,
    }

    def now() -> float:
        return time.perf_counter() - start

    sent = now()
    r = ClientResult(item.index, item.tenant_id, item.slo_class, item.planned_at, sent, len(item.tokens), cap)
    try:
        async with asyncio.timeout(item.abandon_after):
            await _read(client, body, headers, r, now)
    except TimeoutError:
        r.reason = "abandoned"
    except httpx.HTTPError as e:
        r.reason = f"client:{type(e).__name__}"
    if r.end_at is None:
        r.end_at = now()
    return r


async def _read(
    client: httpx.AsyncClient, body: object, headers: dict[str, str], r: ClientResult, now: Callable[[], float]
) -> None:
    async with client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as resp:
        if resp.status_code != 200:
            error = json.loads(await resp.aread())["error"]
            r.reason, r.end_at = error["code"], now()
            r.admitted = resp.status_code in (502, 504) or error["code"] in ("slow_client",)
            return
        r.admitted = True
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            at, data = now(), line[6:]
            if data == "[DONE]":
                r.success, r.end_at = True, at
                return
            frame = json.loads(data)
            if "error" in frame:
                r.reason, r.end_at = frame["error"]["code"], at
                return
            if frame.get("usage"):
                r.input_tokens = frame["usage"]["prompt_tokens"]
            extra = frame.get("sched") or {}
            if extra.get("tokens"):
                r.first_at = r.first_at if r.first_at is not None else at
                r.last_at = at
                r.tokens += extra["tokens"]
                r.frames += 1
                r.count_verified &= extra["verified"]
            if "completion_tokens" in extra:
                r.engine_tokens, r.cached_tokens = extra["completion_tokens"], extra["cached_tokens"]
                r.reason = frame["choices"][0]["finish_reason"]
        r.reason = "missing_terminal"
