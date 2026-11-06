from __future__ import annotations

import asyncio
import hmac
import json
import os
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import parse_qs

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
App = Callable[[Scope, Receive, Send], Awaitable[None]]
Key = tuple[str, int]

PREFIX = "/_sched/"
NOT_EXECUTED = "x-sched-not-executed"
_READ_ONLY = frozenset({"GET", "HEAD", "OPTIONS"})
_REMEMBER = 50_000


class SchedulerShim:
    def __init__(self, app: App) -> None:
        self.app = app
        self.boot_id = uuid.uuid4().hex
        self.token = os.environ.get("SCHED_SHIM_TOKEN", "")
        self.min_incarnation: int | None = None
        self._inflight: dict[Key, tuple[int, asyncio.Task[None]]] = {}
        self._seen: OrderedDict[Key, str] = OrderedDict()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
        elif scope["path"].startswith(PREFIX):
            await self._control(scope, send)
        elif scope["method"] in _READ_ONLY:
            await self.app(scope, receive, send)
        else:
            await self._infer(scope, receive, send)

    async def _infer(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if not self._authorized(headers):
            await _reply(send, 401, {"error": "shim token required"}, not_executed=True)
            return
        try:
            key = (headers["x-sched-request-id"], int(headers["x-sched-attempt"]))
            incarnation = int(headers["x-sched-incarnation"])
        except (KeyError, ValueError):
            await _reply(send, 403, {"error": "exclusive ingress: missing identity"}, not_executed=True)
            return
        if self.min_incarnation is None or incarnation < self.min_incarnation:
            await _reply(send, 409, {"error": "fenced incarnation"}, not_executed=True)
            return
        if key in self._seen or key in self._inflight:
            poisoned = self._seen.get(key) == "poisoned"
            await _reply(send, 409, {"error": "identity already used"}, not_executed=poisoned)
            return
        task = asyncio.ensure_future(self.app(scope, receive, send))
        self._inflight[key] = (incarnation, task)
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.wait({task})
            raise
        finally:
            del self._inflight[key]
            self._remember(key, "cancelled" if task.cancelled() else "finished")
        if not task.cancelled():
            task.result()

    def _remember(self, key: Key, state: str) -> None:
        self._seen[key] = state
        while len(self._seen) > _REMEMBER:
            self._seen.popitem(last=False)

    def _authorized(self, headers: MutableMapping[str, str]) -> bool:
        return hmac.compare_digest(headers.get("x-sched-token", "").encode(), self.token.encode())

    async def _control(self, scope: Scope, send: Send) -> None:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if not self._authorized(headers):
            await _reply(send, 401, {"error": "shim token required"})
            return
        query = {k: v[0] for k, v in parse_qs(scope.get("query_string", b"").decode()).items()}
        action = scope["path"][len(PREFIX) :]
        engine = getattr(getattr(scope.get("app"), "state", None), "engine_client", None)
        try:
            if scope["method"] == "GET" and action == "status":
                body = self._status()
            elif scope["method"] != "POST":
                await _reply(send, 404, {"error": "unknown action"})
                return
            elif action == "cancel":
                key = (query["id"], int(query["attempt"]))
                body = await self._cancel(key, engine, float(query.get("timeout", "5")))
            elif action == "fence":
                body = await self._fence(int(query["incarnation"]), float(query.get("grace", "0")), engine)
            elif action == "reset_cache":
                ok = False if engine is None or self._inflight else await engine.reset_prefix_cache()
                body = {"reset": bool(ok)}
            else:
                await _reply(send, 404, {"error": "unknown action"})
                return
        except (KeyError, ValueError) as e:
            await _reply(send, 400, {"error": f"bad parameters: {e}"})
            return
        await _reply(send, 200, body)

    def _status(self) -> dict[str, Any]:
        return {
            "boot_id": self.boot_id,
            "min_incarnation": self.min_incarnation,
            "inflight": [[*key, inc] for key, (inc, _) in self._inflight.items()],
        }

    async def _cancel(self, key: Key, engine: Any, timeout: float) -> dict[str, Any]:
        entry = self._inflight.get(key)
        if entry is None and key not in self._seen:
            self._remember(key, "poisoned")
            return {"confirmed": True, "state": "never_started"}
        if entry is not None:
            entry[1].cancel()
            await asyncio.wait({entry[1]}, timeout=timeout)
            if not entry[1].done():
                return {"confirmed": False, "state": "handler_still_running"}
        confirmed = await self._barrier(engine, [key], timeout)
        return {"confirmed": confirmed, "state": self._seen.get(key, "cancelled")}

    async def _barrier(self, engine: Any, keys: list[Key], timeout: float) -> bool:
        if engine is None:
            return False
        try:
            async with asyncio.timeout(timeout):
                if keys:
                    await engine.abort([engine_request_id(*k) for k in keys])
                await engine.is_sleeping()
            return True
        except Exception:
            return False

    async def _fence(self, incarnation: int, grace: float, engine: Any) -> dict[str, Any]:
        if self.min_incarnation is not None and incarnation < self.min_incarnation:
            return {"drained": False, "error": "a newer incarnation already fenced this worker"}
        self.min_incarnation = incarnation
        old = {k: t for k, (inc, t) in self._inflight.items() if inc < incarnation}
        if old:
            await asyncio.wait(old.values(), timeout=grace)
            for task in old.values():
                task.cancel()
            await asyncio.wait(old.values(), timeout=5.0)
        stopped = all(t.done() for t in old.values())
        drained = stopped and await self._barrier(engine, list(old), 5.0)
        return {"drained": drained, "boot_id": self.boot_id}


def backend_request_id(request_id: str, attempt: int) -> str:
    return f"{request_id}.{attempt}"


def engine_request_id(request_id: str, attempt: int) -> str:
    return f"cmpl-{backend_request_id(request_id, attempt)}-0"


async def _reply(send: Send, status: int, body: dict[str, Any], *, not_executed: bool = False) -> None:
    payload = json.dumps(body).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]
    if not_executed:
        headers.append((NOT_EXECUTED.encode(), b"1"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": payload})
