from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

from scheduler.admission.limits import Rejection, TenantConfig
from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.core.config import CoreConfig, ReplicaConfig
from scheduler.core.observer import Observer
from scheduler.core.scheduler import SchedulerCore
from scheduler.core.types import (
    CancelLease,
    ClientTerminal,
    Dispatch,
    EngineEvent,
    EventKind,
    Outcome,
    Request,
    SLOClass,
    StartDrain,
    StartRestart,
    Telemetry,
)
from scheduler.observability.trace import FanOut, LengthFeedback, TraceObserver
from scheduler.policies import RoutingPolicy
from scheduler.prediction.length import FrozenLengthPredictor, LengthPredictor
from scheduler.prediction.profile import DEFAULT_PROFILE, LatencyProfile
from workloads.generators import TraceItem
from workloads.results import ClientResult

from .engine import EngineConfig, SimEngine
from .engine import Sequence as EngineSequence

MODEL = "sim"
SIM_TRACE_SECRET = b"sim"

# Prefix keys by (trust group, block size, item index). Share one between clusters only when
# they replay the same trace.
KeyCache = dict[tuple[str, int, int], tuple[bytes, ...]]


@dataclass(frozen=True, slots=True)
class Fault:
    at: float
    replica: int
    kind: Literal["crash", "telemetry_loss", "ambiguous"]
    duration: float = 5.0


@dataclass(frozen=True)
class SimConfig:
    replicas: int = 4
    engine: EngineConfig = field(default_factory=EngineConfig)
    core: Mapping[str, Any] = field(default_factory=dict)
    network: float = 0.001
    metrics_interval: float = 0.4
    health_interval: float = 1.0
    wake_interval: float = 0.1
    restart_seconds: float = 20.0
    warm_start: float = 3.0
    drain: float = 70.0
    prefix_signal: bool = True
    can_confirm_cancel: bool = True
    can_prove_drain: bool = True
    can_restart: bool = True


@dataclass(slots=True)
class SimReport:
    results: list[ClientResult]
    traces: list[dict[str, Any]]
    core: SchedulerCore
    engines: list[SimEngine]
    finished_at: float


@dataclass(slots=True)
class _Replica:
    replica_id: str
    engine: SimEngine
    alive: bool = True
    boot: int = 0
    stepping: bool = False
    mute_until: float = -1.0
    epoch: int = 0


class SimCluster:
    def __init__(
        self,
        cfg: SimConfig,
        policy: RoutingPolicy,
        slos: Mapping[str, SLOClass],
        tenants: Sequence[TenantConfig],
        *,
        profile: LatencyProfile = DEFAULT_PROFILE,
        lengths: LengthPredictor | None = None,
        faults: Sequence[Fault] = (),
        observer: Observer | None = None,
        seed: int = 0,
        key_cache: KeyCache | None = None,
    ) -> None:
        self.cfg, self.slos = cfg, slos
        self._key_cache = {} if key_cache is None else key_cache
        self.now = 0.0
        self._heap: list[tuple[float, int, Callable[[], None]]] = []
        self._seq = 0
        self._lengths = lengths or FrozenLengthPredictor()
        self._keyer = PrefixKeyer(b"simulated-prefix-secret", cfg.engine.block_size)
        self._groups = {t.tenant_id: t.trust_group for t in tenants}
        self._replicas = {f"r{i}": _Replica(f"r{i}", SimEngine(cfg.engine)) for i in range(cfg.replicas)}
        self._true_output: dict[str, int] = {}
        self._results: dict[str, ClientResult] = {}
        self._traces: list[dict[str, Any]] = []
        observers = [TraceObserver(self._traces.append, SIM_TRACE_SECRET), LengthFeedback(self._lengths)]
        self.core = SchedulerCore(
            CoreConfig(**{"model_config_id": MODEL, "seed": seed, **cfg.core}),
            tenants,
            [
                ReplicaConfig(r, cfg.can_confirm_cancel, cfg.can_prove_drain, cfg.can_restart)
                for r in self._replicas
            ],
            policy,
            PrefixIndex(cfg.engine.block_size, enabled=cfg.prefix_signal),
            now=0.0,
            profile=profile,
            observer=FanOut([*observers, *([observer] if observer else [])]),
        )
        self._faults = faults
        self._pump_queued = False

    def at(self, when: float, fn: Callable[[], None]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (when, self._seq, fn))

    def after(self, delay: float, fn: Callable[[], None]) -> None:
        self.at(self.now + delay, fn)

    def run(self, trace: Sequence[TraceItem]) -> SimReport:
        start = self.cfg.warm_start
        for r in self._replicas.values():
            self._poll(r)
            self._probe(r)
        self._wake()
        for item in trace:
            self.at(start + item.planned_at, partial(self._arrive, item))
        for fault in self._faults:
            self.at(start + fault.at, partial(self._inject, fault))
        last = max((i.planned_at for i in trace), default=0.0)
        horizon = start + last + self.cfg.drain
        while self._heap and self._heap[0][0] <= horizon:
            self.now, _, fn = heapq.heappop(self._heap)
            fn()
            self._apply()
            if self._idle(len(trace)):
                break
        results = sorted(self._results.values(), key=lambda r: r.index)
        engines = [r.engine for r in self._replicas.values()]
        return SimReport(results, self._traces, self.core, engines, self.now)

    def _idle(self, expected: int) -> bool:
        return len(self._results) == expected and not self.core.clients and not len(self.core.ledger)

    def _wake(self) -> None:
        self._pump()
        self.after(self.cfg.wake_interval, self._wake)

    def _schedule_pump(self) -> None:
        if not self._pump_queued:
            self._pump_queued = True

            def pump() -> None:
                self._pump_queued = False
                self._pump()

            self.at(self.now, pump)

    def _pump(self) -> None:
        if self.core.pump(self.now):
            self._schedule_pump()

    def _arrive(self, item: TraceItem) -> None:
        slo = self.slos[item.slo_class]
        request_id = f"q{item.index}"
        group = self._groups[item.tenant_id]
        cache_key = (group, self._keyer.block_size, item.index)
        keys = self._key_cache.get(cache_key)
        if keys is None:
            keys = self._keyer.keys(item.tokens, KeyScope(group, MODEL, "sim", "sim"))
            self._key_cache[cache_key] = keys
        request = Request(
            request_id=request_id,
            tenant_id=item.tenant_id,
            arrival=self.now,
            deadline=self.now + slo.deadline,
            model_config_id=MODEL,
            tokens=item.tokens,
            output_cap=item.output_cap,
            predicted_output=self._lengths.predict(slo.name, len(item.tokens), item.output_cap),
            prefix_keys=keys,
            slo=slo,
            trust_group=group,
            size_bytes=4 * len(item.tokens),
        )
        result = self._results[request_id] = ClientResult(
            item.index,
            item.tenant_id,
            item.slo_class,
            self.now,
            self.now,
            len(item.tokens),
            item.output_cap,
        )
        rejection = self.core.submit(request, self.now)
        if isinstance(rejection, Rejection):
            result.reason, result.end_at = rejection.reason, self.now + self.cfg.network
            return
        result.admitted = True
        self._true_output[request_id] = min(item.true_output, item.output_cap)
        if item.abandon_after is not None:
            self.after(item.abandon_after, lambda: self.core.cancel(request_id, self.now))
        self._schedule_pump()

    def _apply(self) -> None:
        for e in self.core.drain_effects():
            match e:
                case Dispatch():
                    self.after(self.cfg.network / 4, partial(self._handoff, e))
                case CancelLease():
                    self.after(self.cfg.network, partial(self._cancel, e))
                case ClientTerminal():
                    self._finish(e)
                case StartDrain():
                    self._drain(e, self.now + e.grace)
                case StartRestart():
                    self._restart(e)

    def _finish(self, e: ClientTerminal) -> None:
        r = self._results[e.request_id]
        r.end_at, r.reason = self.now + self.cfg.network, e.reason
        r.success = e.http_status == 200
        if e.event:
            r.engine_tokens, r.cached_tokens = e.event.completion_tokens, e.event.cached_tokens
        self._true_output.pop(e.request_id, None)

    def _handoff(self, d: Dispatch) -> None:
        if not self.core.handoff(d.lease, self.now):
            self._schedule_pump()
            return
        replica = self._replicas[d.lease.replica_id]
        if not replica.alive:
            self._event(EngineEvent(EventKind.UNSENT, d.lease.key, d.lease.incarnation, detail="refused"))
            return
        replica.engine.add(EngineSequence(d.lease, d.request, self._true_output[d.request.request_id]))
        self._event(EngineEvent(EventKind.STARTED, d.lease.key, d.lease.incarnation))
        self._step(replica)

    def _event(self, ev: EngineEvent) -> None:
        self.core.on_event(ev, self.now)
        if ev.kind not in (EventKind.STARTED, EventKind.TOKENS):
            self._schedule_pump()

    def _step(self, replica: _Replica) -> None:
        if replica.stepping or not replica.alive:
            return
        seconds = replica.engine.begin_step()
        if seconds is None:
            return
        replica.stepping = True
        epoch = replica.epoch
        self.after(seconds, lambda: self._step_done(replica, epoch))

    def _step_done(self, replica: _Replica, epoch: int) -> None:
        if epoch != replica.epoch:
            return
        replica.stepping = False
        core, now, seen = self.core, self.now, self.now + self.cfg.network
        for sequence, tokens, finished in replica.engine.end_step():
            lease, request = sequence.lease, sequence.request
            if request.request_id in core.clients:
                client = self._results[request.request_id]
                if client.first_at is None:
                    client.first_at = seen
                client.last_at = seen
                client.tokens += tokens
                client.frames += 1
            core.on_event(EngineEvent(EventKind.TOKENS, lease.key, lease.incarnation, tokens), now)
            if finished:
                capped = sequence.generated >= request.output_cap
                self._event(
                    EngineEvent(
                        EventKind.TERMINAL,
                        lease.key,
                        lease.incarnation,
                        outcome=Outcome.OUTPUT_CAP if capped else Outcome.NATURAL,
                        prompt_tokens=request.input_count,
                        completion_tokens=sequence.generated,
                        cached_tokens=sequence.cached,
                        detail="length" if capped else "stop",
                    )
                )
        self._step(replica)

    def _cancel(self, e: CancelLease) -> None:
        replica = self._replicas[e.lease.replica_id]
        if not replica.alive:
            return
        replica.engine.abort(e.lease)
        if self.cfg.can_confirm_cancel:
            self._event(EngineEvent(EventKind.CANCEL_ACK, e.lease.key, e.lease.incarnation))

    def _drain(self, e: StartDrain, grace_until: float) -> None:
        if not self.core.awaits(e):
            return
        replica = self._replicas[e.replica_id]
        if replica.alive and (not replica.engine.busy or self.now >= grace_until):
            for seq in (*replica.engine.running, *replica.engine.waiting):
                replica.engine.abort(seq.lease)
            self.core.on_recovery(e, True, self.now, str(replica.boot))
            self._schedule_pump()
            return
        self.after(0.25, lambda: self._drain(e, grace_until))

    def _restart(self, e: StartRestart) -> None:
        replica = self._replicas[e.replica_id]
        self._kill(replica)

        def up() -> None:
            replica.alive = True
            replica.boot += 1
            self.core.on_recovery(e, True, self.now, str(replica.boot))
            self._schedule_pump()

        self.after(self.cfg.restart_seconds, up)

    def _kill(self, replica: _Replica) -> list[EngineSequence]:
        lost = [*replica.engine.running, *replica.engine.waiting]
        replica.engine = SimEngine(self.cfg.engine)
        replica.alive, replica.stepping = False, False
        replica.epoch += 1
        return lost

    def _inject(self, f: Fault) -> None:
        replica = list(self._replicas.values())[f.replica]
        if f.kind == "telemetry_loss":
            replica.mute_until = self.now + f.duration
            return
        lost = self._kill(replica) if f.kind == "crash" else replica.engine.running[:1]
        for seq in lost:
            self._event(EngineEvent(EventKind.AMBIGUOUS, seq.lease.key, seq.lease.incarnation, detail=f.kind))

    def _poll(self, replica: _Replica) -> None:
        if replica.alive and self.now >= replica.mute_until:
            e = replica.engine
            t = Telemetry(
                replica.replica_id,
                self.now,
                MODEL,
                running=len(e.running),
                waiting=len(e.waiting),
                kv_utilization=min(1.0, e.kv_used / self.cfg.engine.kv_tokens),
                preemptions_total=float(e.preemptions),
                prefix_queries_total=float(e.query_tokens),
                prefix_hits_total=float(e.hit_tokens),
                boot_id=str(replica.boot),
            )
            self.after(self.cfg.network, lambda: self.core.on_telemetry(t, self.now))
        self.after(self.cfg.metrics_interval, lambda: self._poll(replica))

    def _probe(self, replica: _Replica) -> None:
        self.core.on_health(replica.replica_id, replica.alive, self.now)
        self.after(self.cfg.health_interval, lambda: self._probe(replica))
