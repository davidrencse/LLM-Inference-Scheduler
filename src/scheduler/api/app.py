from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from scheduler.config import Config
from scheduler.core.types import WorkerState

from .errors import ApiError, error_body
from .gateway import Gateway


def create_app(cfg: Config) -> FastAPI:
    gateway = Gateway(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await gateway.start()
        try:
            yield
        finally:
            await gateway.stop()

    app = FastAPI(title="Inference scheduler", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.gateway = gateway

    @app.exception_handler(ApiError)
    async def on_error(_: Request, e: ApiError) -> JSONResponse:
        headers = {"retry-after": "1"} if e.code in ("queue_full", "tenant_rate_quota") else None
        return JSONResponse(error_body(e.code, e.message, e.status), e.status, headers=headers)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await gateway.chat(request)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        core = gateway.runtime.core
        ready = sum(w.state is WorkerState.READY for w in core.workers.values())
        ok = ready > 0 and core.accepting
        return JSONResponse({"ready": ok, "ready_replicas": ready}, 200 if ok else 503)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        if gateway._metrics_token is not None:
            gateway.require(request, gateway._metrics_token)
        return Response(gateway.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/admin/workers")
    async def workers(request: Request) -> dict[str, Any]:
        gateway.require(request, gateway._admin_token)
        core = gateway.runtime.core
        return {
            rid: {
                "state": w.state,
                "reason": w.reason,
                "incarnation": w.incarnation,
                "outstanding": core.ledger.count(rid),
                "cap": w.cap,
            }
            for rid, w in core.workers.items()
        }

    @app.post("/admin/workers/{replica_id}/recover")
    async def recover(replica_id: str, request: Request) -> dict[str, bool]:
        gateway.require(request, gateway._admin_token)
        if replica_id not in gateway.runtime.core.workers:
            raise ApiError(404, "unknown_replica")
        return {"started": gateway.runtime.operator_recover(replica_id)}

    return app
