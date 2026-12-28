from __future__ import annotations

import heapq
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from scheduler.admission.drr import DeficitRoundRobin, QueuedItem
from scheduler.admission.limits import Rejection, TenantConfig, TenantRate
from scheduler.cache.index import NO_HINT, PrefixHint, PrefixIndex
from scheduler.policies.base import Candidate, RoutingContext, RoutingPolicy
from scheduler.prediction.cost import WorkModel, predict
from scheduler.prediction.profile import DEFAULT_PROFILE, LatencyProfile

from .config import Admission, CoreConfig, ReplicaConfig
from .ledger import LeaseRecord, Ledger
from .lifecycle import advance
from .observer import DecisionInfo, LeaseClosed, Observer
from .supervisor import Worker, WorkerSupervisor
from .types import (
    CancelLease,
    ClientTerminal,
    Dispatch,
    Effect,
    EngineEvent,
    EventKind,
    Lease,
    LeaseKey,
    LeaseStatus,
    Outcome,
    ReplicaSnapshot,
    Request,
    RequestState,
    StartDrain,
    StartRestart,
    Telemetry,
    WorkerState,
)


@dataclass(slots=True)
class ClientRecord:
    request: Request
    state: RequestState
    lease: LeaseKey | None = None


class SchedulerCore:
    def __init__(
        self,
        cfg: CoreConfig,
        tenants: Sequence[TenantConfig],
        replicas: Sequence[ReplicaConfig],
        policy: RoutingPolicy,
        index: PrefixIndex,
        *,
        now: float,
        profile: LatencyProfile = DEFAULT_PROFILE,
        work: WorkModel | None = None,
        incarnation_base: int = 1,
        observer: Observer | None = None,
    ) -> None:
        self.cfg = cfg
        self.policy = policy
        self.index = index
        self.profile = profile
        self.work = work or WorkModel()
        self.observer = observer or Observer()
        self.tenants = {t.tenant_id: t for t in tenants}
        self.max_charge = max(self.work.work(cfg.context_limit, 0), self.work.work(0, cfg.context_limit))
        self.queue = DeficitRoundRobin(
            {t.tenant_id: t.weight for t in tenants},
            cfg.quantum,
            max(self.max_charge, cfg.quantum),
            cfg.debt_floor,
        )
        self.ledger = Ledger(cfg.tombstone_ttl, cfg.max_tombstones)
        self.clients: dict[str, ClientRecord] = {}
        self._rates = {t.tenant_id: TenantRate(t, now) for t in tenants}
        self._effects: deque[Effect] = deque()
        self._timers: list[tuple[float, str, int]] = []
        self._sequence = 0
        self._snapshots: dict[str, tuple[tuple[object, ...], ReplicaSnapshot]] = {}
        self.late_events = 0
        self.accepting = True
        self.supervisor = WorkerSupervisor(
            cfg,
            replicas,
            self,
            self.ledger,
            index,
            self._effects,
            self.observer,
            now=now,
            incarnation_base=incarnation_base,
        )
        self.workers = self.supervisor.workers

    def submit(self, request: Request, now: float) -> Rejection | None:
        state = advance(RequestState.RECEIVED, RequestState.VALIDATED)
        rejection = self._validate(request, now)
        if rejection:
            advance(state, RequestState.REJECTED)
            return rejection
        self.clients[request.request_id] = ClientRecord(request, advance(state, RequestState.QUEUED))
        self.queue.enqueue(QueuedItem(request, self.charge_for(request), now))
        self._push_timer(request.deadline, request.request_id, 0)
        return None

    def _validate(self, r: Request, now: float) -> Rejection | None:
        cfg, tenant = self.cfg, self.tenants.get(r.tenant_id)
        if tenant is None:
            return Rejection(401, "unknown_tenant")
        if r.request_id in self.clients:
            return Rejection(409, "duplicate_request_id")
        if r.input_count < 1 or r.output_cap < 1:
            return Rejection(400, "empty_prompt_or_output_cap")
        if r.input_count + r.output_cap > cfg.context_limit:
            return Rejection(400, "context_limit_exceeded")
        if r.model_config_id != cfg.model_config_id:
            return Rejection(400, "unknown_model")
        if not now < r.deadline < float("inf"):
            return Rejection(504, "deadline_already_passed")
        if not self.accepting:
            return Rejection(503, "shutting_down")
        if self.supervisor.all_offline:
            return Rejection(503, "no_recoverable_replica")
        size, q = r.input_count + r.output_cap, self.queue.tenant(r.tenant_id)
        if len(q.items) >= tenant.max_queued or q.tokens + size > tenant.max_queued_tokens:
            return Rejection(429, "tenant_queue_quota")
        if self.queue.count >= cfg.max_queued or self.queue.size_bytes + r.size_bytes > cfg.max_queued_bytes:
            return Rejection(503, "queue_full")
        if sum(t.tokens for t in self.queue.tenants()) + size > cfg.max_queued_tokens:
            return Rejection(503, "queue_full")
        if not self._rates[r.tenant_id].admit(size, now):
            return Rejection(429, "tenant_rate_quota")
        return None

    def charge_for(self, r: Request) -> float:
        return self.work.work(r.input_count, min(r.predicted_output, r.output_cap))

    def cancel(
        self,
        request_id: str,
        now: float,
        reason: str = "client_disconnect",
        state: RequestState = RequestState.CANCELLED,
        http_status: int = 499,
    ) -> None:
        client = self.clients.get(request_id)
        if client is None:
            return
        outcome = Outcome.TIMEOUT if state is RequestState.EXPIRED else Outcome.CANCELLED
        rec = self.ledger.get(client.lease) if client.lease else None
        if client.lease is None:
            self.queue.remove(client.request.tenant_id, request_id)
        elif rec is not None:
            rec.client_outcome = outcome
            if rec.status is LeaseStatus.RESERVED:
                self._close(rec, now, "unsent", outcome, refund=True)
            else:
                self._request_cancel(rec, now, LeaseStatus.CANCEL_REQUESTED)
        self._finish(client, now, state, reason, http_status, outcome)

    def pump(self, now: float) -> bool:
        self.tick(now)
        scans = self.queue.scans
        eligible: dict[str, list[Worker]] = {}

        def fits(i: QueuedItem) -> bool:
            if not self._tenant_has_room(i):
                return False
            found = eligible[i.request.request_id] = self._eligible(i, now)
            return bool(found)

        for _ in range(self.cfg.dispatch_batch):
            item = self.queue.select(fits)
            if item is None:
                return False
            self._reserve(item, eligible[item.request.request_id], now)
            if self.queue.scans - scans >= self.cfg.scan_budget:
                break
        return self.queue.count > 0

    def _tenant_has_room(self, item: QueuedItem) -> bool:
        tenant = item.request.tenant_id
        return self.ledger.tenant_count(tenant) < self.tenants[tenant].max_outstanding

    def _eligible(self, item: QueuedItem, now: float) -> list[Worker]:
        return [w for w in self.workers.values() if self._has_room(w, item, now)]

    def _has_room(self, w: Worker, item: QueuedItem, now: float) -> bool:
        if w.state is not WorkerState.READY or not self.supervisor.is_fresh(w, now):
            return False
        assert w.telemetry is not None
        if w.telemetry.model_config_id != item.request.model_config_id:
            return False
        load = self.ledger.load(w.cfg.replica_id)
        need = item.request.input_count + item.request.output_cap
        capacity = w.telemetry.kv_capacity_tokens
        if capacity is not None and load.footprint + need > capacity:
            return False
        if load.count == 0:
            return True
        work = self.work.work(load.prefill, load.decode)
        return load.count < w.cap and work + item.charge <= self.cfg.max_outstanding_work

    def snapshot(self, w: Worker) -> ReplicaSnapshot:
        load, t = self.ledger.load(w.cfg.replica_id), w.telemetry
        # Everything a snapshot is built from; most replicas are untouched between two decisions.
        basis = (load.version, t, w.incarnation, w.state, w.cap)
        cached = self._snapshots.get(w.cfg.replica_id)
        if cached is not None and cached[0] == basis:
            return cached[1]
        seen = t.received_at if t else float("-inf")
        snap = ReplicaSnapshot(
            replica_id=w.cfg.replica_id,
            incarnation=w.incarnation,
            received_at=seen,
            health=w.state,
            model_config_id=t.model_config_id if t else "",
            outstanding=load.count,
            outstanding_work=self.work.work(load.prefill, load.decode),
            outstanding_prefill=load.prefill,
            outstanding_decode=load.decode,
            dispatched_since_telemetry=self.ledger.started_since(w.cfg.replica_id, seen),
            active_count=t.running if t else None,
            waiting_count=t.waiting if t else None,
            kv_utilization=t.kv_utilization if t else None,
            outstanding_cap=w.cap,
        )
        self._snapshots[w.cfg.replica_id] = (basis, snap)
        return snap

    def _reserve(self, item: QueuedItem, eligible: Sequence[Worker], now: float) -> None:
        started = time.perf_counter()
        r = item.request
        hints: dict[int, PrefixHint] = {}
        candidates = []
        for w in eligible:
            snap = self.snapshot(w)
            hint = self.index.lookup(w.cfg.replica_id, r.prefix_keys, r.input_count, now)
            hints[w.index] = hint
            timing = (
                predict(self.profile, r, snap, hint.tokens, hint.confidence, hint.calibrated)
                if self.policy.needs_timing
                else None
            )
            candidates.append(Candidate(snap, w.index, hint.tokens, hint.confidence, timing))
        ctx = RoutingContext(now, self._sequence, len(self.workers), self.cfg.seed)
        self._sequence += 1
        choice = self.policy.select(r, candidates, ctx)
        client = self.clients[r.request_id]
        if choice.predicted_feasible is False and self.cfg.admission is Admission.REJECT_INFEASIBLE:
            self.queue.remove(r.tenant_id, r.request_id)
            self._finish(client, now, RequestState.FAILED, "predicted_infeasible", 503, None)
            return
        snap = choice.candidate.snapshot
        lease = Lease(
            LeaseKey(r.request_id, r.attempt), snap.replica_id, snap.incarnation, item.charge, now, r.deadline
        )
        hint = hints.get(choice.candidate.index, NO_HINT)
        self.queue.charge(item)
        self.ledger.reserve(
            LeaseRecord(lease, r, float(r.input_count), predicted_hit=hint.tokens, hit_age=hint.age)
        )
        client.state = advance(client.state, RequestState.RESERVED)
        client.lease = lease.key
        self._effects.append(Dispatch(lease, r))
        elapsed = time.perf_counter() - started
        self.observer.decision(DecisionInfo(lease, r, choice, len(candidates), elapsed))

    def handoff(self, lease: Lease, now: float) -> bool:
        rec = self.ledger.get(lease.key, lease.incarnation)
        if rec is None or rec.status is not LeaseStatus.RESERVED:
            return False
        client = self.clients.get(lease.key.request_id)
        if client is None:
            self._close(rec, now, "unsent", Outcome.CANCELLED, refund=True)
            return False
        if now >= lease.deadline:
            self._expire(client, now)
            return False
        w = self.workers[lease.replica_id]
        if w.state is not WorkerState.READY or w.incarnation != lease.incarnation:
            self.requeue_unsent(rec, now, "worker_not_ready")
            return False
        rec.status = LeaseStatus.HANDED_OFF
        rec.handoff_at = now
        client.state = advance(client.state, RequestState.DISPATCHING)
        return True

    def on_event(self, ev: EngineEvent, now: float) -> bool:
        rec = self.ledger.get(ev.key, ev.incarnation)
        if rec is None:
            self.late_events += 1
            self.observer.late_event(ev)
            return False
        kind = ev.kind
        client = self.clients.get(ev.key.request_id)
        if kind is EventKind.TOKENS:
            self._on_tokens(rec, client, ev.tokens, now)
            return True
        w = self.workers[rec.lease.replica_id]
        if kind is EventKind.UNSENT and rec.acknowledged:
            kind = EventKind.AMBIGUOUS
        match kind:
            case EventKind.STARTED:
                rec.acknowledged = True
                if rec.status is LeaseStatus.HANDED_OFF:
                    rec.status = LeaseStatus.ACTIVE
                if client and client.state is RequestState.DISPATCHING:
                    client.state = advance(client.state, RequestState.RUNNING)
            case EventKind.TERMINAL:
                w.failures = 0
                if ev.cached_tokens is not None:
                    self.index.observe(rec.lease.replica_id, rec.predicted_hit, rec.hit_age, ev.cached_tokens)
                self._close(rec, now, "terminal", ev.outcome, event=ev)
                if client:
                    reason = ev.detail or "stop"
                    self._finish(client, now, RequestState.COMPLETED, reason, 200, ev.outcome, ev)
            case EventKind.FAILED:
                self._close(rec, now, "failed", Outcome.FAILURE, event=ev)
                if client:
                    self._finish(
                        client, now, RequestState.FAILED, ev.detail or "engine_error", 502, Outcome.FAILURE
                    )
            case EventKind.CANCEL_ACK:
                self._close(rec, now, "cancel_confirmed", Outcome.CANCELLED, event=ev)
                if client:
                    self._finish(client, now, RequestState.FAILED, "aborted", 502, Outcome.FAILURE)
                self.supervisor.resolved(w, now)
            case EventKind.UNSENT:
                self.supervisor.transport_failure(w, now)
                self.requeue_unsent(rec, now, ev.detail or "connect_failed")
                self.supervisor.resolved(w, now)
            case EventKind.AMBIGUOUS:
                if rec.status is LeaseStatus.CANCEL_REQUESTED:
                    return True
                if client:
                    self._finish(client, now, RequestState.FAILED, "upstream_uncertain", 502, Outcome.FAILURE)
                self._request_cancel(rec, now, LeaseStatus.UNCERTAIN)
                w.failures += 1
                self.supervisor.isolate(w, now, "ambiguous_transport", resolve_first=True)
        return True

    def _on_tokens(self, rec: LeaseRecord, client: ClientRecord | None, tokens: int, now: float) -> None:
        rec.acknowledged = True
        if tokens <= 0:
            return
        if rec.first_token_at is None:
            rec.first_token_at = now
            self.index.learn(rec.lease.replica_id, rec.request.prefix_keys, now)
        rec.last_token_at = now
        self.ledger.progress(rec, tokens)
        if client is not None and client.state is not RequestState.STREAMING:
            if client.state in (RequestState.DISPATCHING, RequestState.RUNNING):
                client.state = advance(client.state, RequestState.STREAMING)

    def on_health(self, replica_id: str, ok: bool, now: float) -> None:
        self.supervisor.on_health(replica_id, ok, now)

    def on_telemetry(self, t: Telemetry, now: float) -> None:
        self.supervisor.on_telemetry(t, now)

    def awaits(self, effect: StartDrain | StartRestart) -> bool:
        return self.supervisor.awaits(effect)

    def on_recovery(
        self, effect: StartDrain | StartRestart, proven: bool, now: float, boot_id: str | None = None
    ) -> None:
        self.supervisor.on_recovery(effect, proven, now, boot_id)

    def operator_recover(self, replica_id: str, now: float) -> bool:
        return self.supervisor.operator_recover(replica_id, now)

    def retire(self, replica_id: str, now: float, why: str) -> None:
        for rec in self.ledger.on_replica(replica_id):
            client = self.clients.get(rec.lease.key.request_id)
            if rec.status is LeaseStatus.RESERVED:
                self.requeue_unsent(rec, now, why)
                continue
            self._close(rec, now, why, Outcome.FAILURE)
            if client:
                self._finish(client, now, RequestState.FAILED, why, 502, Outcome.FAILURE)

    def fail_queued(self, now: float, why: str) -> None:
        for client in [c for c in self.clients.values() if c.lease is None]:
            self.queue.remove(client.request.tenant_id, client.request.request_id)
            self._finish(client, now, RequestState.FAILED, why, 503, None)

    def tick(self, now: float) -> None:
        while self._timers and self._timers[0][0] <= now:
            _, request_id, attempt = heapq.heappop(self._timers)
            if attempt == 0:
                client = self.clients.get(request_id)
                if client is not None and client.request.deadline <= now:
                    self._expire(client, now)
                continue
            rec = self.ledger.get(LeaseKey(request_id, attempt))
            if rec is not None and rec.cancel_deadline is not None and rec.cancel_deadline <= now:
                self.supervisor.cancel_overdue(rec.lease.replica_id, now)
        self.supervisor.tick(now)
        self.ledger.expire_tombstones(now)

    def next_timer(self) -> float | None:
        return self._timers[0][0] if self._timers else None

    def _push_timer(self, at: float, request_id: str, attempt: int) -> None:
        heapq.heappush(self._timers, (at, request_id, attempt))
        if len(self._timers) > 64 + 4 * (len(self.clients) + len(self.ledger)):
            self._timers = [
                t
                for t in self._timers
                if (t[1] in self.clients if t[2] == 0 else self.ledger.get(LeaseKey(t[1], t[2])) is not None)
            ]
            heapq.heapify(self._timers)

    def drain_effects(self) -> list[Effect]:
        out = list(self._effects)
        self._effects.clear()
        return out

    def shutdown(self, now: float) -> None:
        self.accepting = False
        for request_id in list(self.clients):
            self.cancel(request_id, now, "shutdown", RequestState.FAILED, 503)

    def _expire(self, client: ClientRecord, now: float) -> None:
        self.cancel(client.request.request_id, now, "deadline_exceeded", RequestState.EXPIRED, 504)

    def _finish(
        self,
        client: ClientRecord,
        now: float,
        state: RequestState,
        reason: str,
        http_status: int,
        outcome: Outcome | None,
        event: EngineEvent | None = None,
    ) -> None:
        client.state = advance(client.state, state)
        del self.clients[client.request.request_id]
        effect = ClientTerminal(client.request.request_id, state, reason, http_status, outcome, event)
        self._effects.append(effect)
        self.observer.client_terminal(client.request, effect, now)

    def _request_cancel(self, rec: LeaseRecord, now: float, status: LeaseStatus) -> None:
        rec.status = status
        rec.cancel_deadline = now + self.cfg.cancel_budget
        self._push_timer(rec.cancel_deadline, *rec.lease.key)
        self._effects.append(CancelLease(rec.lease))

    def requeue_unsent(self, rec: LeaseRecord, now: float, why: str) -> None:
        self._close(rec, now, "unsent", None, refund=True)
        client = self.clients.get(rec.lease.key.request_id)
        if client is None:
            return
        client.lease = None
        if now >= client.request.deadline:
            self._finish(client, now, RequestState.EXPIRED, "deadline_exceeded", 504, Outcome.TIMEOUT)
        elif client.request.attempt >= self.cfg.max_attempts:
            self._finish(client, now, RequestState.FAILED, why, 503, Outcome.FAILURE)
        else:
            client.state = advance(client.state, RequestState.QUEUED)
            client.request = replace(client.request, attempt=client.request.attempt + 1)
            self.queue.enqueue(QueuedItem(client.request, self.charge_for(client.request), now), front=True)

    def _close(
        self,
        rec: LeaseRecord,
        now: float,
        why: str,
        outcome: Outcome | None,
        *,
        refund: bool = False,
        event: EngineEvent | None = None,
    ) -> None:
        key, r = rec.lease.key, rec.request
        if self.ledger.release(key, rec.lease.incarnation, now, why) is None:
            raise RuntimeError(f"double release of {key}")
        outcome = rec.client_outcome or outcome
        charged = rec.lease.reserved_work
        if refund:
            self.queue.adjust(r.tenant_id, charged)
            self.observer.lease_closed(LeaseClosed(rec, why, outcome, 0.0, True, None, now))
            return
        cached = event.cached_tokens if event else None
        complete = event is not None and event.completion_tokens is not None and cached is not None
        executed: float | None = None
        if event is not None and event.completion_tokens is not None:
            prompt = event.prompt_tokens if event.prompt_tokens is not None else r.input_count
            executed = self.work.work(prompt - (cached or 0), event.completion_tokens)
        elif rec.generated > 0:
            executed = self.work.work(r.input_count, rec.generated)
        if executed is not None:
            limit = self.cfg.max_reconcile
            self.queue.adjust(r.tenant_id, max(-limit, min(limit, charged - executed)))
        self.observer.lease_closed(LeaseClosed(rec, why, outcome, executed, complete, cached, now))
