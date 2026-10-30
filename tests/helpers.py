from __future__ import annotations

from collections.abc import Callable
from typing import Any

from scheduler.admission.limits import Rejection, TenantConfig
from scheduler.cache.index import PrefixIndex
from scheduler.core.config import CoreConfig, ReplicaConfig
from scheduler.core.observer import Observer
from scheduler.core.scheduler import SchedulerCore
from scheduler.core.types import (
    ClientTerminal,
    Dispatch,
    Effect,
    EngineEvent,
    EventKind,
    Lease,
    Outcome,
    ReplicaSnapshot,
    Request,
    SLOClass,
    StartDrain,
    StartRestart,
    Telemetry,
    WorkerState,
)
from scheduler.policies import Candidate, RoutingPolicy, make_policy
from scheduler.prediction.cost import TimingPrediction

SLO = SLOClass("interactive", 1.0, 0.05, 30.0)


def make_request(
    rid: str = "a",
    *,
    tenant: str = "t0",
    n: int = 100,
    cap: int = 50,
    predicted: float | None = None,
    arrival: float = 10.0,
    slo: SLOClass = SLO,
    keys: tuple[bytes, ...] = (),
    deadline: float | None = None,
) -> Request:
    return Request(
        request_id=rid,
        tenant_id=tenant,
        arrival=arrival,
        deadline=arrival + slo.deadline if deadline is None else deadline,
        model_config_id="m",
        tokens=tuple(range(n)),
        output_cap=cap,
        predicted_output=float(cap if predicted is None else predicted),
        prefix_keys=keys,
        slo=slo,
        size_bytes=n,
    )


def make_candidate(
    index: int,
    *,
    ttft: float = 0.1,
    tpot: float = 0.01,
    outstanding: int = 0,
    work: float = 0.0,
    hit: int = 0,
    q: float = 0.0,
    running: int | None = 0,
    waiting: int | None = 0,
    since: int = 0,
    kv: float | None = 0.0,
) -> Candidate:
    snap = ReplicaSnapshot(
        replica_id=f"r{index}",
        incarnation=1,
        received_at=0.0,
        health=WorkerState.READY,
        model_config_id="m",
        outstanding=outstanding,
        outstanding_work=work,
        outstanding_prefill=0.0,
        outstanding_decode=0.0,
        dispatched_since_telemetry=since,
        active_count=running,
        waiting_count=waiting,
        kv_utilization=kv,
        outstanding_cap=32,
    )
    return Candidate(snap, index, hit, q, TimingPrediction(ttft, tpot, q, False))


class Harness:
    def __init__(
        self,
        replicas: int = 1,
        *,
        policy: RoutingPolicy | None = None,
        tenants: list[TenantConfig] | None = None,
        confirm: bool = True,
        drain: bool = True,
        restart: bool = True,
        ready: bool = True,
        observer: Observer | None = None,
        **core: Any,
    ) -> None:
        self.now = 0.0
        self.boot = {f"r{i}": "boot0" for i in range(replicas)}
        self.log: list[Effect] = []
        self.core = SchedulerCore(
            CoreConfig(model_config_id="m", **core),
            tenants or [TenantConfig("t0")],
            [ReplicaConfig(f"r{i}", confirm, drain, restart) for i in range(replicas)],
            policy or make_policy("least_work"),
            PrefixIndex(16),
            now=0.0,
            observer=observer,
        )
        if ready:
            for e in self.take(StartDrain):
                self.core.on_recovery(e, True, self.now, "boot0")
            self.advance(1.0)
            for e in self.take(StartRestart):
                self.core.on_recovery(e, True, self.now, "boot0")
            self.advance(4.0)
            assert all(w.state is WorkerState.READY for w in self.core.workers.values())

    def beat(self, *skip: str, running: int = 0) -> None:
        for r in self.core.workers:
            if r not in skip:
                self.core.on_health(r, True, self.now)
                self.core.on_telemetry(
                    Telemetry(r, self.now, "m", running=running, waiting=0, boot_id=self.boot[r]), self.now
                )

    def advance(self, seconds: float, *skip: str, running: int = 0, step: float = 0.5) -> None:
        end = self.now + seconds
        while self.now < end - 1e-9:
            self.now = min(end, self.now + step)
            self.beat(*skip, running=running)
            self.core.tick(self.now)

    def take(self, kind: type[Any]) -> list[Any]:
        self.log += self.core.drain_effects()
        out = [e for e in self.log if isinstance(e, kind)]
        self.log = [e for e in self.log if not isinstance(e, kind)]
        return out

    def submit(self, rid: str = "a", **kw: Any) -> Rejection | None:
        return self.core.submit(make_request(rid, arrival=self.now, **kw), self.now)

    def pump(self) -> list[Dispatch]:
        while self.core.pump(self.now):
            pass
        return self.take(Dispatch)

    def start(self, rid: str = "a", **kw: Any) -> Lease:
        assert self.submit(rid, **kw) is None
        (d,) = self.pump()
        assert self.core.handoff(d.lease, self.now)
        return d.lease

    def event(self, kind: EventKind, lease: Lease, **kw: Any) -> bool:
        return self.core.on_event(EngineEvent(kind, lease.key, lease.incarnation, **kw), self.now)

    def finish(self, lease: Lease, tokens: int = 10, cached: int = 0) -> bool:
        return self.event(
            EventKind.TERMINAL,
            lease,
            outcome=Outcome.NATURAL,
            prompt_tokens=100,
            completion_tokens=tokens,
            cached_tokens=cached,
        )

    def terminals(self) -> list[ClientTerminal]:
        return self.take(ClientTerminal)

    def state(self, replica: str = "r0") -> WorkerState:
        return self.core.workers[replica].state


def policy_from(fn: Callable[[list[Candidate]], Candidate]) -> RoutingPolicy:
    from scheduler.policies import Choice

    class Fixed(RoutingPolicy):
        def select(self, request: Request, candidates: Any, ctx: Any) -> Choice:
            return Choice(fn(list(candidates)))

    return Fixed()
