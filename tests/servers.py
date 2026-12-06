from __future__ import annotations

import asyncio
import hashlib
import socket
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import httpx
import uvicorn

from scheduler.api.app import create_app
from scheduler.api.gateway import Gateway
from scheduler.config import Config
from scheduler.core.types import WorkerState
from sim.mock_engine import MockState, create_mock

SHIM_TOKEN = "shim-token"
ENV = {
    "SCHED_PREFIX_SECRET": "prefix-secret-0123456789",
    "SCHED_SHIM_TOKEN": SHIM_TOKEN,
    "BENCH_TOKEN": "bench-token",
    "ADMIN_TOKEN": "admin-token",
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@asynccontextmanager
async def serve(app: Any, port: int | None = None) -> AsyncIterator[str]:
    port = port or free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical", timeout_graceful_shutdown=1)
    )
    with _no_signals(server):
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


@contextmanager
def _no_signals(server: uvicorn.Server) -> Iterator[None]:
    @contextmanager
    def nothing() -> Iterator[None]:
        yield

    server.capture_signals = nothing  # type: ignore[method-assign]
    yield


def config(urls: list[str], **over: Any) -> Config:
    raw: dict[str, Any] = {
        "model": {
            "name": "mock",
            "revision": "r",
            "config_id": "mock@1",
            "tokenizer": "mock",
            "context_limit": 2000,
        },
        "slo_classes": {
            "interactive": {"ttft": 1.0, "tpot": 0.05, "deadline": 10.0},
            "short": {"ttft": 0.2, "tpot": 0.05, "deadline": 0.5},
        },
        "tenants": [
            {
                "id": name,
                "key_sha256": hashlib.sha256(f"key-{name}".encode()).hexdigest(),
                "allowed_classes": ["short"],
            }
            for name in ("alice", "bob")
        ],
        "replicas": [{"id": f"r{i}", "url": u} for i, u in enumerate(urls)],
        "scheduler": {
            "cancel_budget": 1.0,
            "drain_grace": 0.5,
            "drain_budget": 3.0,
            "restart_budget": 15.0,
            "startup_budget": 15.0,
            "backoff_base": 0.05,
        },
        "runtime": {"metrics_interval": 0.05, "health_interval": 0.05},
        "benchmark_token_env": "BENCH_TOKEN",
        "admin_token_env": "ADMIN_TOKEN",
    }
    for key, value in over.items():
        raw[key] = {**raw[key], **value} if isinstance(raw.get(key), dict) else value
    return Config.model_validate(raw)


class Stack:
    def __init__(self, gateway: Gateway, client: httpx.AsyncClient, mocks: list[MockState], url: str) -> None:
        self.gateway, self.client, self.mocks, self.url = gateway, client, mocks, url
        self.core = gateway.runtime.core

    async def until(self, predicate: Any, timeout: float = 8.0) -> None:
        async with asyncio.timeout(timeout):
            while not predicate():
                await asyncio.sleep(0.01)

    async def ready(self, replica: str = "r0") -> None:
        await self.until(lambda: self.core.workers[replica].state is WorkerState.READY, 20)


@asynccontextmanager
async def stack(
    replicas: int = 1, *, shim: bool = True, replica: dict[str, Any] | None = None, **over: Any
) -> AsyncIterator[Stack]:
    mocks = [MockState() for _ in range(replicas)]
    engines = [serve(create_mock(m, shim=shim)) for m in mocks]
    urls = [await e.__aenter__() for e in engines]
    cfg = config(urls, **over)
    if replica:
        cfg = cfg.model_copy(update={"replicas": [r.model_copy(update=replica) for r in cfg.replicas]})
    if not shim:
        cfg = cfg.model_copy(update={"replicas": [r.model_copy(update={"shim": False}) for r in cfg.replicas]})
    app = create_app(cfg)
    try:
        async with serve(app) as url, httpx.AsyncClient(base_url=url, timeout=15) as client:
            s = Stack(app.state.gateway, client, mocks, url)
            if shim:
                for r in s.core.workers:
                    await s.ready(r)
            yield s
    finally:
        for e in engines:
            await e.__aexit__(None, None, None)


def body(content: str = "hello world", cap: int = 8, **over: Any) -> dict[str, Any]:
    return {
        "model": "mock",
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": cap,
        "stream": True,
        **over,
    }


def auth(tenant: str = "alice", **extra: str) -> dict[str, str]:
    return {"authorization": f"Bearer key-{tenant}", **extra}


BENCH = auth(**{"x-benchmark-token": "bench-token"})
