from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from scheduler.core.types import EngineEvent, EventKind, Lease, Outcome, Request, Telemetry

from .base import Capabilities, RecoveryProof, StreamItem, WorkerController
from .shim import NOT_EXECUTED, backend_request_id

_UNSENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_METRIC = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)", re.M)


@dataclass(frozen=True, slots=True)
class VllmConfig:
    replica_id: str
    base_url: str
    model: str
    model_config_id: str
    engine_version: str = "0.33.0"
    shim: bool = True
    shim_token: str = ""
    api_key: str | None = None
    prompt_token_details: bool = True
    kv_capacity_tokens: int | None = None
    connect_timeout: float = 2.0
    read_timeout: float = 60.0
    control_timeout: float = 5.0
    max_connections: int = 64


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, _, value in _METRIC.findall(text):
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


class VllmAdapter:
    def __init__(
        self,
        cfg: VllmConfig,
        *,
        salt_for: Callable[[str], str] | None = None,
        controller: WorkerController | None = None,
        clock: Callable[[], float] = time.perf_counter,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        self.replica_id = cfg.replica_id
        self.capabilities = Capabilities(
            confirm_cancel=cfg.shim,
            prove_drain=cfg.shim,
            restart=controller is not None,
            token_counts=True,
            cached_tokens=cfg.prompt_token_details,
        )
        self._salt_for, self._controller, self._clock = salt_for, controller, clock
        auth = {"authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self._auth = auth | ({"x-sched-token": cfg.shim_token} if cfg.shim else {})
        self._data = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=self._auth,
            transport=transport,
            timeout=httpx.Timeout(cfg.read_timeout, connect=cfg.connect_timeout, pool=0.5),
            limits=httpx.Limits(max_connections=cfg.max_connections, keepalive_expiry=2.0),
        )
        self._ctl = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers=self._auth,
            transport=transport,
            timeout=cfg.control_timeout,
            limits=httpx.Limits(max_connections=16, keepalive_expiry=2.0),
        )
        self._verified: tuple[str | None, str] | None = None

    def _payload(self, r: Request) -> dict[str, Any]:
        body: dict[str, Any] = {
            **r.sampling,
            "model": self.cfg.model,
            "prompt": list(r.tokens),
            "max_tokens": r.output_cap,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
            "stream_interval": 1,
            "request_id": backend_request_id(r.request_id, r.attempt),
        }
        if self._salt_for:
            body["cache_salt"] = self._salt_for(r.trust_group)
        return body

    async def dispatch(self, request: Request, lease: Lease) -> AsyncIterator[StreamItem]:
        def item(kind: EventKind, detail: str = "", **kw: Any) -> StreamItem:
            return StreamItem(EngineEvent(kind, lease.key, lease.incarnation, detail=detail, **kw))

        headers = {
            "x-sched-request-id": lease.key.request_id,
            "x-sched-attempt": str(lease.key.attempt),
            "x-sched-incarnation": str(lease.incarnation),
        }
        try:
            async with self._data.stream(
                "POST", "/v1/completions", json=self._payload(request), headers=headers
            ) as resp:
                if resp.status_code != 200:
                    if resp.headers.get(NOT_EXECUTED):
                        yield item(EventKind.UNSENT, "refused_by_worker")
                    elif resp.status_code < 500:
                        yield item(EventKind.FAILED, f"engine_rejected_{resp.status_code}")
                    else:
                        yield item(EventKind.AMBIGUOUS, f"engine_status_{resp.status_code}")
                    return
                yield item(EventKind.STARTED)
                async for out in self._relay(resp, lease):
                    yield out
        except _UNSENT as e:
            yield item(EventKind.UNSENT, type(e).__name__)
        except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError) as e:
            yield item(EventKind.AMBIGUOUS, type(e).__name__)

    async def _relay(self, resp: httpx.Response, lease: Lease) -> AsyncIterator[StreamItem]:
        def event(kind: EventKind, **kw: Any) -> EngineEvent:
            return EngineEvent(kind, lease.key, lease.incarnation, **kw)

        finish: str | None = None
        usage: dict[str, Any] | None = None
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                if finish is None or finish == "abort":
                    yield StreamItem(event(EventKind.FAILED, detail="engine_aborted"))
                    return
                details = (usage or {}).get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens")
                if cached is None and usage is not None and self.cfg.prompt_token_details:
                    cached = 0
                yield StreamItem(
                    event(
                        EventKind.TERMINAL,
                        outcome=Outcome.OUTPUT_CAP if finish == "length" else Outcome.NATURAL,
                        prompt_tokens=usage["prompt_tokens"] if usage else None,
                        completion_tokens=usage["completion_tokens"] if usage else None,
                        cached_tokens=cached,
                        detail=finish,
                    ),
                    finish_reason=finish,
                )
                return
            chunk = json.loads(data)
            if "error" in chunk:
                yield StreamItem(event(EventKind.FAILED, detail="engine_stream_error"))
                return
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", ()):
                ids, text = choice.get("token_ids"), choice.get("text") or ""
                finish = choice.get("finish_reason") or finish
                count = len(ids) if ids is not None else int(bool(text))
                if count or text:
                    yield StreamItem(event(EventKind.TOKENS, tokens=count), text, None, ids is not None)
        yield StreamItem(event(EventKind.AMBIGUOUS, detail="stream_ended_without_terminal"))

    async def cancel(self, lease: Lease) -> bool:
        if not self.cfg.shim:
            return False
        timeout = self.cfg.control_timeout * 0.4
        params: dict[str, str | int | float] = {
            "id": lease.key.request_id,
            "attempt": lease.key.attempt,
            "timeout": timeout,
        }
        try:
            resp = await self._ctl.post("/_sched/cancel", params=params)
            return resp.status_code == 200 and resp.json()["confirmed"] is True
        except (httpx.HTTPError, ValueError, KeyError):
            return False

    async def check_health(self) -> bool:
        try:
            return (await self._ctl.get("/health")).status_code == 200
        except httpx.HTTPError:
            return False

    async def poll_metrics(self) -> Telemetry:
        resp = await self._ctl.get("/metrics")
        resp.raise_for_status()
        received = self._clock()
        m = parse_metrics(resp.text)
        started = m.get("process_start_time_seconds")
        boot = str(started) if started is not None else None
        if self.cfg.shim:
            boot = (await self._ctl.get("/_sched/status")).raise_for_status().json()["boot_id"]
        if self._verified is None or self._verified[0] != boot:
            self._verified = (boot, await self._identity())

        def count(name: str) -> int | None:
            return int(m[name]) if name in m else None

        return Telemetry(
            replica_id=self.replica_id,
            received_at=received,
            model_config_id=self._verified[1],
            running=count("vllm:num_requests_running"),
            waiting=count("vllm:num_requests_waiting"),
            kv_utilization=m.get("vllm:kv_cache_usage_perc"),
            kv_capacity_tokens=self.cfg.kv_capacity_tokens,
            preemptions_total=m.get("vllm:num_preemptions_total"),
            prefix_queries_total=m.get("vllm:prefix_cache_queries_total"),
            prefix_hits_total=m.get("vllm:prefix_cache_hits_total"),
            boot_id=boot,
        )

    async def _identity(self) -> str:
        version = (await self._ctl.get("/version")).raise_for_status().json()["version"]
        models = (await self._ctl.get("/v1/models")).raise_for_status().json()["data"]
        if version != self.cfg.engine_version or self.cfg.model not in {m["id"] for m in models}:
            return f"mismatch:{version}"
        return self.cfg.model_config_id

    async def drain(self, new_incarnation: int, grace: float) -> RecoveryProof:
        if not self.cfg.shim:
            return RecoveryProof(False)
        try:
            resp = await self._ctl.post(
                "/_sched/fence",
                params={"incarnation": new_incarnation, "grace": grace},
                timeout=grace + 12.0,
            )
            body = resp.json()
        except (httpx.HTTPError, ValueError):
            return RecoveryProof(False)
        if resp.status_code != 200 or body.get("drained") is not True:
            return RecoveryProof(False)
        return RecoveryProof(True, body["boot_id"])

    async def restart(self, new_incarnation: int) -> RecoveryProof:
        if self._controller is None or not await self._controller.stop():
            return RecoveryProof(False)
        await self._controller.start()
        while True:
            if self.cfg.shim:
                proof = await self.drain(new_incarnation, 0.0)
                if proof.proven:
                    return proof
            elif await self.check_health():
                return RecoveryProof(True)
            await asyncio.sleep(0.5)

    async def aclose(self) -> None:
        await self._data.aclose()
        await self._ctl.aclose()
