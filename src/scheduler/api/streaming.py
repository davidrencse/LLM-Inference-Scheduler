from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from typing import Any

from fastapi.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from scheduler.core.runtime import SchedulerRuntime
from scheduler.core.stream import StreamBuffer
from scheduler.core.types import ClientTerminal, RequestState
from scheduler.workers.base import StreamItem

from .errors import error_body


class ChatStream(Response):
    def __init__(
        self,
        runtime: SchedulerRuntime,
        model: str,
        request_id: str,
        buffer: StreamBuffer,
        *,
        include_usage: bool,
        benchmark: bool,
    ) -> None:
        super().__init__()
        self._runtime, self._model = runtime, model
        self._id, self._buffer = request_id, buffer
        self._usage, self._benchmark = include_usage, benchmark

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def disconnected() -> None:
            while (await receive())["type"] != "http.disconnect":
                pass

        relay = asyncio.ensure_future(self._relay(scope, receive, send))
        gone = asyncio.ensure_future(disconnected())
        reason = "client_disconnect"
        try:
            await asyncio.wait({relay, gone}, return_when=asyncio.FIRST_COMPLETED)
            if relay.done():
                relay.result()
        except (TimeoutError, OSError):
            reason = "slow_client"
        finally:
            relay.cancel()
            gone.cancel()
            self._runtime.cancel(self._id, reason)

    async def _relay(self, scope: Scope, receive: Receive, send: Send) -> None:
        item = await self._buffer.get()
        if isinstance(item, ClientTerminal) and item.state is not RequestState.COMPLETED:
            body = error_body(item.reason, item.reason, item.http_status)
            response = JSONResponse(body, item.http_status, headers={"x-request-id": self._id})
            await response(scope, receive, send)
            return
        headers = [
            (b"content-type", b"text/event-stream; charset=utf-8"),
            (b"cache-control", b"no-store"),
            (b"x-accel-buffering", b"no"),
            (b"x-request-id", self._id.encode()),
        ]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await self._write(send, self._chunk({"role": "assistant", "content": ""}))
        while isinstance(item, StreamItem):
            extra = {"tokens": item.event.tokens, "verified": item.count_verified}
            await self._write(send, self._chunk({"content": item.text}, sched=extra))
            item = await self._buffer.get()
        for frame in self._ending(item):
            await self._write(send, frame)
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    def _ending(self, end: ClientTerminal) -> list[str]:
        if end.state is not RequestState.COMPLETED:
            return [json.dumps(error_body(end.reason, end.reason, end.http_status))]
        ev = end.event
        engine = {"completion_tokens": ev.completion_tokens, "cached_tokens": ev.cached_tokens} if ev else {}
        frames = [self._chunk({}, finish=end.reason, sched=engine)]
        if self._usage and ev and ev.prompt_tokens is not None and ev.completion_tokens is not None:
            usage = {
                "prompt_tokens": ev.prompt_tokens,
                "completion_tokens": ev.completion_tokens,
                "total_tokens": ev.prompt_tokens + ev.completion_tokens,
            }
            frames.append(json.dumps(self._envelope() | {"choices": [], "usage": usage}))
        return [*frames, "[DONE]"]

    async def _write(self, send: Send, data: str) -> None:
        async with asyncio.timeout(self._runtime.cfg.write_timeout):
            await send({"type": "http.response.body", "body": f"data: {data}\n\n".encode(), "more_body": True})

    def _envelope(self) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{self._id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self._model,
        }

    def _chunk(
        self, delta: Mapping[str, str], finish: str | None = None, sched: Mapping[str, Any] | None = None
    ) -> str:
        body = self._envelope() | {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if self._benchmark and sched is not None:
            body["sched"] = sched
        return json.dumps(body)
