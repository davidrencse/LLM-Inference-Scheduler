from __future__ import annotations

import asyncio
import os
import socket
import sys

import httpx
import pytest

from scheduler.core.types import WorkerState
from scheduler.workers.control import SubprocessController
from tests.servers import BENCH, SHIM_TOKEN, auth, body, config, free_port, serve, stack

URL = "/v1/chat/completions"


async def test_dropped_stream_is_reconciled_by_identity():
    async with stack() as s:
        s.mocks[0].faults.update(drop_after=3)
        r = await s.client.post(URL, json=body(), headers=auth())
        assert '"code": "upstream_uncertain"' in r.text and "[DONE]" not in r.text
        await s.until(lambda: len(s.core.ledger) == 0)
        s.mocks[0].faults.clear()
        await s.ready()
        assert (await s.client.post(URL, json=body(), headers=auth())).status_code == 200
        assert len(s.mocks[0].executed) == 2


async def test_missing_terminal_is_not_success():
    async with stack() as s:
        s.mocks[0].faults.update(no_terminal=True)
        r = await s.client.post(URL, json=body(), headers=auth())
        assert "[DONE]" not in r.text and "upstream_uncertain" in r.text


async def test_unconfirmable_cleanup_goes_offline():
    async with stack(scheduler={"drain_budget": 1.0, "cancel_budget": 0.5}) as s:
        s.mocks[0].faults.update(ttft=30.0, barrier_hang=True)
        r = await s.client.post(URL, json=body(), headers=auth(**{"x-slo-class": "short"}))
        assert r.status_code == 504
        assert len(s.core.ledger) == 1
        await s.until(lambda: s.core.workers["r0"].state is WorkerState.OFFLINE, 15)
        assert (await s.client.get("/readyz")).status_code == 503
        assert (await s.client.post(URL, json=body(), headers=auth())).status_code == 503
        s.mocks[0].faults.clear()
        await asyncio.sleep(0.3)
        assert s.core.workers["r0"].state is WorkerState.OFFLINE
        admin = {"authorization": "Bearer admin-token"}
        assert (await s.client.post("/admin/workers/r0/recover", headers=admin)).json() == {"started": True}
        await s.ready()
        assert (await s.client.post(URL, json=body(), headers=auth())).status_code == 200


async def test_without_shim_or_controller_nothing_is_provable():
    async with stack(shim=False) as s:
        await s.until(lambda: s.core.workers["r0"].state is WorkerState.OFFLINE)
        assert (await s.client.post(URL, json=body(), headers=auth())).status_code == 503
        assert s.mocks[0].executed == []


async def test_metrics_outage_blocks_then_recovers():
    async with stack(scheduler={"telemetry_stale": 0.3}) as s:
        s.mocks[0].faults.update(no_metrics=True)
        await s.until(lambda: s.core.workers["r0"].state is WorkerState.SUSPECT)
        r = await s.client.post(URL, json=body(), headers=auth(**{"x-slo-class": "short"}))
        assert r.status_code == 504 and s.mocks[0].executed == []
        s.mocks[0].faults.clear()
        await s.ready()


async def test_phantom_engine_work_is_isolated():
    async with stack(scheduler={"mismatch_grace": 0.2}) as s:
        seen = []
        original = s.core.observer.worker_state
        s.core.observer.worker_state = lambda *a: (seen.append(a[3]), original(*a))
        s.mocks[0].phantom = 1
        await s.until(lambda: "unexplained_engine_work" in seen)


async def test_wrong_engine_version_is_never_used():
    async with stack() as s:
        s.mocks[0].version = "9.9.9"
        s.gateway.runtime.adapters["r0"]._verified = None
        await s.until(lambda: s.core.workers["r0"].telemetry.model_config_id.startswith("mismatch"))
        r = await s.client.post(URL, json=body(), headers=auth(**{"x-slo-class": "short"}))
        assert r.status_code == 504 and s.mocks[0].executed == []


async def test_dead_replica_fails_over():
    async with stack(2) as s:
        s.mocks[0].healthy = False
        await s.until(lambda: s.core.workers["r0"].state is not WorkerState.READY)
        for i in range(4):
            assert (await s.client.post(URL, json=body(f"q{i}"), headers=auth())).status_code == 200
        assert s.mocks[0].executed == [] and len(s.mocks[1].executed) == 4


async def test_slow_client_is_bounded():
    over = {"runtime": {"stream_buffer": 4, "write_timeout": 0.3}, "server": {"max_body_bytes": 10_000}}
    async with stack(**over) as s:
        s.mocks[0].faults.update(tpot=0.0, coalesce=200, natural=10**9)
        port = int(s.url.rsplit(":", 1)[1])
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        sock.setblocking(False)
        loop = asyncio.get_running_loop()
        await loop.sock_connect(sock, ("127.0.0.1", port))
        import json

        payload = json.dumps(body(cap=1900, ignore_eos=True)).encode()
        head = (
            f"POST {URL} HTTP/1.1\r\nhost: x\r\nauthorization: Bearer key-alice\r\n"
            f"x-benchmark-token: bench-token\r\ncontent-length: {len(payload)}\r\n\r\n"
        ).encode()
        s.gateway.runtime.adapters["r0"] = Flood(s.gateway.runtime.adapters["r0"])
        await loop.sock_sendall(sock, head + payload)
        await s.until(lambda: s.core.clients)
        rid = next(iter(s.core.clients))
        buffer = s.gateway.runtime._streams[rid]
        await s.until(lambda: not s.core.clients)
        assert len(buffer) <= 4
        await s.until(lambda: len(s.core.ledger) == 0)
        sock.close()


class Flood:
    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def dispatch(self, request, lease):
        from dataclasses import replace

        async for item in self._inner.dispatch(request, lease):
            yield replace(item, text=item.text * 5000) if item.text else item


async def test_scheduler_restart_fences_old_work():
    async with stack() as s:
        s.mocks[0].faults.update(ttft=30.0)
        old = asyncio.create_task(s.client.post(URL, json=body(), headers=auth()))
        await s.until(lambda: s.mocks[0].running)
        old_incarnation = s.core.workers["r0"].incarnation
        from scheduler.api.app import create_app

        replacement = create_app(s.gateway.cfg)
        async with serve(replacement):
            core = replacement.state.gateway.runtime.core
            await s.until(lambda: core.workers["r0"].state is WorkerState.READY)
            assert core.workers["r0"].incarnation > old_incarnation
            assert s.mocks[0].running == {}
            s.mocks[0].faults.clear()
            await asyncio.gather(old, return_exceptions=True)
            executed = len(s.mocks[0].executed)
            await s.client.post(URL, json=body(), headers=auth(**{"x-slo-class": "short"}))
            assert len(s.mocks[0].executed) == executed


@pytest.mark.parametrize("victim", ["idle", "busy"])
async def test_killed_process_is_restarted_and_fenced(victim):
    port = free_port()
    command = [sys.executable, "-m", "sim.mock_engine", "--port", str(port), "--tpot", "0.05"]
    cfg = config([f"http://127.0.0.1:{port}"], scheduler={"isolate_after": 0.5, "drain_budget": 1.0})
    env = {"PYTHONPATH": os.getcwd()}
    replica = cfg.replicas[0].model_copy(update={"command": command, "env": env})
    cfg = cfg.model_copy(update={"replicas": [replica]})
    from scheduler.api.app import create_app

    app = create_app(cfg)
    async with serve(app) as url, httpx.AsyncClient(base_url=url, timeout=20) as client:
        gateway = app.state.gateway
        core, controller = gateway.runtime.core, gateway._controllers[0]

        async def wait(predicate, timeout=20.0):
            async with asyncio.timeout(timeout):
                while not predicate():
                    await asyncio.sleep(0.02)

        await wait(lambda: core.workers["r0"].state is WorkerState.READY)
        first, pid = core.workers["r0"].incarnation, controller.pid
        inflight = None
        if victim == "busy":
            inflight = asyncio.create_task(client.post(URL, json=body(cap=16), headers=BENCH))
            await wait(lambda: any(r.generated for r in core.ledger.on_replica("r0")))
        controller._process.kill()
        if inflight:
            assert "[DONE]" not in (await inflight).text
        await wait(lambda: core.workers["r0"].incarnation > first and core.workers["r0"].state == "ready")
        assert controller.pid != pid and len(core.ledger) == 0
        assert (await client.post(URL, json=body(), headers=auth())).status_code == 200


async def test_controller_cannot_stop_what_it_did_not_start():
    assert await SubprocessController(["x"]).stop() is False


async def test_shim_poisoning_exclusive_ingress_and_fencing():
    from sim.mock_engine import MockState, create_mock

    state = MockState()
    async with (
        serve(create_mock(state)) as url,
        httpx.AsyncClient(base_url=url, headers={"x-sched-token": SHIM_TOKEN}) as c,
    ):
        payload = {"model": "mock", "prompt": [1, 2], "max_tokens": 2, "request_id": "a.1"}

        def ids(rid: str, incarnation: int) -> dict[str, str]:
            return {
                "x-sched-request-id": rid,
                "x-sched-attempt": "1",
                "x-sched-incarnation": str(incarnation),
            }

        async def send(rid: str, incarnation: int) -> httpx.Response:
            return await c.post("/v1/completions", json=payload, headers=ids(rid, incarnation))

        closed = await send("a", 5)
        assert closed.status_code == 409 and closed.headers["x-sched-not-executed"] == "1"
        assert (await c.post("/_sched/fence", params={"incarnation": 5})).json()["drained"] is True
        assert (await c.post("/v1/completions", json=payload)).status_code == 403
        assert (await send("old", 4)).headers["x-sched-not-executed"] == "1"
        cancelled = await c.post("/_sched/cancel", params={"id": "late", "attempt": 1})
        assert cancelled.json() == {"confirmed": True, "state": "never_started"}
        assert (await send("late", 5)).headers["x-sched-not-executed"] == "1"
        assert state.executed == []
        assert (await send("a", 5)).status_code == 200
        duplicate = await send("a", 5)
        assert duplicate.status_code == 409 and "x-sched-not-executed" not in duplicate.headers
        assert (await c.post("/_sched/fence", params={"incarnation": 4})).json()["drained"] is False
        denied = await httpx.AsyncClient(base_url=url).get("/_sched/status")
        assert denied.status_code == 401
