from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Any

from scheduler.admission.limits import Rejection
from scheduler.workers.base import StreamItem, WorkerAdapter

from .scheduler import SchedulerCore
from .stream import StreamBuffer
from .types import (
    CancelLease,
    ClientTerminal,
    Dispatch,
    EngineEvent,
    EventKind,
    Lease,
    LeaseKey,
    Request,
    StartDrain,
    StartRestart,
)

log = logging.getLogger("scheduler")


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    metrics_interval: float = 0.4
    health_interval: float = 1.0
    periodic_wake: float = 0.1
    stream_buffer: int = 256
    write_timeout: float = 10.0
    transport_slots: int = 64


class SchedulerRuntime:
    def __init__(
        self,
        core: SchedulerCore,
        adapters: Mapping[str, WorkerAdapter],
        cfg: RuntimeConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if set(adapters) != set(core.workers):
            raise ValueError("every configured replica needs exactly one adapter")
        self.core, self.adapters, self.clock = core, dict(adapters), clock
        self.cfg = cfg or RuntimeConfig()
        self._slots = {r: asyncio.Semaphore(self.cfg.transport_slots) for r in adapters}
        self._streams: dict[str, StreamBuffer] = {}
        self._dispatches: dict[LeaseKey, asyncio.Task[None]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._wake = asyncio.Event()

    async def start(self) -> None:
        self._spawn(self._owner_loop())
        for adapter in self.adapters.values():
            self._spawn(self._metrics_loop(adapter))
            self._spawn(self._health_loop(adapter))
        self._changed()

    async def stop(self) -> None:
        self.core.shutdown(self.clock())
        self._changed()
        await asyncio.sleep(0)
        cancels = [t for t in self._tasks if t.get_name().startswith("cancel:")]
        if cancels:
            await asyncio.wait(cancels, timeout=2.0)
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for adapter in self.adapters.values():
            await adapter.aclose()

    def _spawn(self, coro: Coroutine[Any, Any, None], name: str | None = None) -> asyncio.Task[None]:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._reap)
        return task

    def _reap(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("scheduler task %s crashed", task.get_name(), exc_info=task.exception())

    def submit(self, request: Request) -> StreamBuffer | Rejection:
        rejection = self.core.submit(request, self.clock())
        if rejection is not None:
            return rejection
        buffer = self._streams[request.request_id] = StreamBuffer(self.cfg.stream_buffer)
        self._wake.set()
        return buffer

    def cancel(self, request_id: str, reason: str) -> None:
        self.core.cancel(request_id, self.clock(), reason)
        self._changed()

    def operator_recover(self, replica_id: str) -> bool:
        ok = self.core.operator_recover(replica_id, self.clock())
        self._changed()
        return ok

    async def _owner_loop(self) -> None:
        while True:
            self._wake.clear()
            more = self.core.pump(self.clock())
            self._apply_effects()
            if more:
                await asyncio.sleep(0)
                continue
            wait = self.cfg.periodic_wake
            timer = self.core.next_timer()
            if timer is not None:
                wait = min(wait, max(0.0, timer - self.clock()))
            try:
                async with asyncio.timeout(wait):
                    await self._wake.wait()
            except TimeoutError:
                pass

    def _changed(self) -> None:
        self._apply_effects()
        self._wake.set()

    def _apply_effects(self) -> None:
        for effect in self.core.drain_effects():
            match effect:
                case Dispatch(lease=lease):
                    task = self._spawn(self._dispatch(effect), f"dispatch:{lease.key}")
                    self._dispatches[lease.key] = task
                case CancelLease(lease=lease):
                    self._spawn(self._cancel(lease), f"cancel:{lease.key}")
                case ClientTerminal(request_id=request_id):
                    buffer = self._streams.pop(request_id, None)
                    if buffer is not None:
                        buffer.finish(effect)
                case StartDrain() | StartRestart():
                    self._spawn(self._recover(effect), f"recover:{effect.replica_id}")

    async def _dispatch(self, d: Dispatch) -> None:
        slots, held = self._slots[d.lease.replica_id], False
        try:
            try:
                async with asyncio.timeout_at(self._loop_time(d.lease.deadline)):
                    await slots.acquire()
                    held = True
            except TimeoutError:
                await asyncio.sleep(max(0.0, d.lease.deadline - self.clock()))
            if not self.core.handoff(d.lease, self.clock()):
                self._changed()
                return
            await self._consume(d)
        finally:
            self._dispatches.pop(d.lease.key, None)
            if held:
                slots.release()

    def _loop_time(self, at: float) -> float:
        return asyncio.get_running_loop().time() + (at - self.clock())

    async def _consume(self, d: Dispatch) -> None:
        request_id, ended = d.request.request_id, False
        try:
            async for item in self.adapters[d.lease.replica_id].dispatch(d.request, d.lease):
                self.core.on_event(item.event, self.clock())
                if item.event.kind in (EventKind.STARTED, EventKind.TOKENS):
                    self._apply_effects()
                    await self._deliver(request_id, item)
                else:
                    ended = True
                    self._changed()
        except Exception:
            log.exception("adapter failure on %s", d.lease.replica_id)
        if not ended:
            self.core.on_event(
                EngineEvent(EventKind.AMBIGUOUS, d.lease.key, d.lease.incarnation, detail="adapter_ended_early"),
                self.clock(),
            )
            self._changed()

    async def _deliver(self, request_id: str, item: StreamItem) -> None:
        buffer = self._streams.get(request_id)
        if (
            buffer is not None
            and item.event.kind is EventKind.TOKENS
            and not await buffer.put(item, self.cfg.write_timeout)
        ):
            self.cancel(request_id, "slow_client")

    async def _cancel(self, lease: Lease) -> None:
        confirmed = await self.adapters[lease.replica_id].cancel(lease)
        if confirmed:
            self.core.on_event(EngineEvent(EventKind.CANCEL_ACK, lease.key, lease.incarnation), self.clock())
        task = self._dispatches.get(lease.key)
        if task is not None:
            task.cancel()
        self._changed()

    async def _recover(self, effect: StartDrain | StartRestart) -> None:
        adapter = self.adapters[effect.replica_id]
        step = asyncio.create_task(self._prove(adapter, effect))
        try:
            while not step.done():
                await asyncio.wait({step}, timeout=0.25)
                if not self.core.awaits(effect):
                    return
            proven, boot_id = step.result()
            self.core.on_recovery(effect, proven, self.clock(), boot_id)
            self._changed()
        finally:
            step.cancel()

    @staticmethod
    async def _prove(adapter: WorkerAdapter, effect: StartDrain | StartRestart) -> tuple[bool, str | None]:
        if isinstance(effect, StartRestart):
            proof = await adapter.restart(effect.new_incarnation)
            return proof.proven, proof.boot_id
        delay = 0.1
        while True:
            proof = await adapter.drain(effect.new_incarnation, effect.grace)
            if proof.proven:
                return True, proof.boot_id
            await asyncio.sleep(delay)
            delay = min(2.0, delay * 2)

    async def _metrics_loop(self, adapter: WorkerAdapter) -> None:
        while True:
            try:
                telemetry = await adapter.poll_metrics()
                self.core.on_telemetry(telemetry, self.clock())
                self._changed()
            except Exception as e:
                log.debug("metrics poll failed on %s: %s", adapter.replica_id, type(e).__name__)
            await asyncio.sleep(self.cfg.metrics_interval)

    async def _health_loop(self, adapter: WorkerAdapter) -> None:
        while True:
            ok = await adapter.check_health()
            self.core.on_health(adapter.replica_id, ok, self.clock())
            self._changed()
            await asyncio.sleep(self.cfg.health_interval)
