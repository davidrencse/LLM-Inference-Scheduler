from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from scheduler.cache.index import PrefixIndex

from .config import CoreConfig, ReplicaConfig
from .ledger import LeaseRecord, Ledger
from .observer import Observer
from .types import (
    Effect,
    LeaseStatus,
    StartDrain,
    StartRestart,
    Telemetry,
    WorkerState,
)


@dataclass(slots=True)
class Worker:
    cfg: ReplicaConfig
    index: int
    incarnation: int
    cap: int
    state: WorkerState = WorkerState.ISOLATED
    reason: str = "startup"
    pending_incarnation: int | None = None
    state_deadline: float | None = None
    clean_at: float | None = None
    telemetry: Telemetry | None = None
    boot_id: str | None = None
    healthy: bool = False
    health_at: float = float("-inf")
    good_samples: int = 0
    failures: int = 0
    blocked_until: float = 0.0
    mismatches: int = 0
    mismatch_since: float | None = None
    preemptions: float | None = None
    cap_changed_at: float = float("-inf")


class LeaseHost(Protocol):
    def requeue_unsent(self, rec: LeaseRecord, now: float, why: str) -> None: ...
    def retire(self, replica_id: str, now: float, why: str) -> None: ...
    def fail_queued(self, now: float, why: str) -> None: ...


class WorkerSupervisor:
    def __init__(
        self,
        cfg: CoreConfig,
        replicas: Sequence[ReplicaConfig],
        host: LeaseHost,
        ledger: Ledger,
        index: PrefixIndex,
        effects: deque[Effect],
        observer: Observer,
        *,
        now: float,
        incarnation_base: int,
    ) -> None:
        self.cfg, self.ledger, self.index, self.observer = cfg, ledger, index, observer
        self._host, self._effects = host, effects
        self._incarnation = incarnation_base
        self._rng = random.Random(cfg.seed)
        self.workers = {
            r.replica_id: Worker(r, i, self._next_incarnation(), cfg.max_outstanding)
            for i, r in enumerate(replicas)
        }
        for w in self.workers.values():
            self._begin_drain(w, now, cfg.startup_budget)

    def is_fresh(self, w: Worker, now: float) -> bool:
        return (
            w.healthy
            and now - w.health_at <= self.cfg.health_stale
            and w.telemetry is not None
            and now - w.telemetry.received_at <= self.cfg.telemetry_stale
        )

    def on_health(self, replica_id: str, ok: bool, now: float) -> None:
        w = self.workers[replica_id]
        if ok:
            w.healthy, w.health_at = True, now
            w.good_samples += 1
            self._maybe_ready(w, now)
            return
        w.healthy, w.good_samples = False, 0
        if w.state is WorkerState.READY:
            self._set_state(w, WorkerState.SUSPECT, "health_failed")

    def on_telemetry(self, t: Telemetry, now: float) -> None:
        w = self.workers[t.replica_id]
        if w.telemetry is not None and t.received_at < w.telemetry.received_at:
            return
        w.telemetry = t
        if t.boot_id is not None and t.boot_id != w.boot_id:
            previous, w.boot_id = w.boot_id, t.boot_id
            w.preemptions, w.mismatches, w.mismatch_since = None, 0, None
            if previous is not None:
                self.index.reset(t.replica_id)
                if w.state is not WorkerState.RESTARTING:
                    self.isolate(w, now, "engine_identity_changed")
        self._adapt_cap(w, t, now)
        self._check_mismatch(w, t, now)
        self._maybe_ready(w, now)

    def awaits(self, effect: StartDrain | StartRestart) -> bool:
        w = self.workers[effect.replica_id]
        expected = WorkerState.DRAINING if isinstance(effect, StartDrain) else WorkerState.RESTARTING
        return w.state is expected and w.pending_incarnation == effect.new_incarnation

    def on_recovery(
        self, effect: StartDrain | StartRestart, proven: bool, now: float, boot_id: str | None = None
    ) -> None:
        if not self.awaits(effect):
            return
        w = self.workers[effect.replica_id]
        expected = w.state
        if not proven:
            if expected is WorkerState.DRAINING:
                self._begin_restart(w, now)
            else:
                self._go_offline(w, now, "stop_cannot_be_proven")
            return
        self._host.retire(
            w.cfg.replica_id, now, "drain_proven" if expected is WorkerState.DRAINING else "process_terminated"
        )
        w.incarnation = effect.new_incarnation
        w.pending_incarnation = None
        w.clean_at = now
        w.good_samples = w.failures = w.mismatches = 0
        w.blocked_until, w.mismatch_since = now, None
        if expected is WorkerState.RESTARTING:
            self.index.reset(effect.replica_id)
            w.preemptions = None
        if boot_id is not None or expected is WorkerState.RESTARTING:
            if w.boot_id not in (None, boot_id):
                self.index.reset(effect.replica_id)
            w.boot_id = boot_id

    def operator_recover(self, replica_id: str, now: float) -> bool:
        w = self.workers[replica_id]
        if w.state is not WorkerState.OFFLINE:
            return False
        w.reason = "operator_recover"
        self._begin_drain(w, now, self.cfg.startup_budget)
        return True

    def transport_failure(self, w: Worker, now: float) -> None:
        w.failures += 1
        self._back_off(w, now)
        if w.state is WorkerState.READY:
            self._set_state(w, WorkerState.SUSPECT, "connect_failed")

    def isolate(self, w: Worker, now: float, reason: str, *, resolve_first: bool = False) -> None:
        if w.state in (WorkerState.DRAINING, WorkerState.RESTARTING) and w.clean_at is not None:
            pass
        elif w.state not in (WorkerState.READY, WorkerState.SUSPECT):
            return
        w.clean_at = None
        self._set_state(w, WorkerState.ISOLATED, reason)
        for rec in self.ledger.on_replica(w.cfg.replica_id):
            if rec.status is LeaseStatus.RESERVED:
                self._host.requeue_unsent(rec, now, "worker_isolated")
        if resolve_first and w.cfg.can_confirm_cancel:
            w.state_deadline = now + self.cfg.cancel_budget
        else:
            self._begin_drain(w, now, self.cfg.drain_budget)

    def resolved(self, w: Worker, now: float) -> None:
        if w.state is not WorkerState.ISOLATED:
            return
        if any(r.status is LeaseStatus.UNCERTAIN for r in self.ledger.on_replica(w.cfg.replica_id)):
            return
        w.state_deadline = None
        self._back_off(w, now)
        self._set_state(w, WorkerState.SUSPECT, "identities_reconciled")

    @property
    def all_offline(self) -> bool:
        return all(w.state is WorkerState.OFFLINE for w in self.workers.values())

    def cancel_overdue(self, replica_id: str, now: float) -> None:
        w = self.workers[replica_id]
        if w.state is WorkerState.ISOLATED:
            self._begin_drain(w, now, self.cfg.drain_budget)
        else:
            self.isolate(w, now, "cleanup_exceeded_budget")

    def tick(self, now: float) -> None:
        for w in self.workers.values():
            if w.state is WorkerState.READY and not self.is_fresh(w, now):
                w.good_samples = 0
                self._set_state(w, WorkerState.SUSPECT, "stale")
            if w.state is WorkerState.SUSPECT and self._silent_for(w, now) > self.cfg.isolate_after:
                self.isolate(w, now, "unreachable")
            if w.state_deadline is not None and w.state_deadline <= now:
                w.state_deadline = None
                self._budget_spent(w, now)

    def _budget_spent(self, w: Worker, now: float) -> None:
        if w.state is WorkerState.ISOLATED:
            self._begin_drain(w, now, self.cfg.drain_budget)
        elif w.state is WorkerState.DRAINING:
            self._begin_restart(w, now)
        elif w.state is WorkerState.RESTARTING:
            self._go_offline(w, now, "restart_budget_exceeded")

    def _adapt_cap(self, w: Worker, t: Telemetry, now: float) -> None:
        if t.preemptions_total is None:
            return
        previous, w.preemptions = w.preemptions, t.preemptions_total
        if previous is not None and t.preemptions_total > previous:
            if now - w.cap_changed_at >= self.cfg.cap_cooldown:
                w.cap = max(self.cfg.cap_floor, int(w.cap * self.cfg.cap_shrink))
                w.cap_changed_at = now
        elif w.cap < self.cfg.max_outstanding and now - w.cap_changed_at >= self.cfg.cap_grow_after:
            w.cap += 1
            w.cap_changed_at = now

    def _check_mismatch(self, w: Worker, t: Telemetry, now: float) -> None:
        if w.state is not WorkerState.READY or t.running is None or t.waiting is None:
            w.mismatches, w.mismatch_since = 0, None
            return
        if t.running + t.waiting <= self.ledger.count(w.cfg.replica_id):
            w.mismatches, w.mismatch_since = 0, None
            return
        w.mismatches += 1
        if w.mismatch_since is None:
            w.mismatch_since = now
        if w.mismatches >= self.cfg.mismatch_samples and now - w.mismatch_since >= self.cfg.mismatch_grace:
            w.mismatches, w.mismatch_since = 0, None
            self.isolate(w, now, "unexplained_engine_work")

    def _set_state(self, w: Worker, state: WorkerState, reason: str) -> None:
        old, w.state, w.reason = w.state, state, reason
        if old is not state:
            self.observer.worker_state(w.cfg.replica_id, old, state, reason)

    def _maybe_ready(self, w: Worker, now: float) -> None:
        if not self.is_fresh(w, now) or w.good_samples < self.cfg.reentry_samples or now < w.blocked_until:
            return
        if w.state is WorkerState.SUSPECT:
            self._set_state(w, WorkerState.READY, "fresh")
        elif w.state in (WorkerState.DRAINING, WorkerState.RESTARTING) and w.clean_at is not None:
            assert w.telemetry is not None
            if min(w.telemetry.received_at, w.health_at) > w.clean_at:
                w.state_deadline = None
                self._set_state(w, WorkerState.READY, "recovered")

    def _back_off(self, w: Worker, now: float) -> None:
        base = min(self.cfg.backoff_max, self.cfg.backoff_base * 2 ** min(w.failures - 1, 16))
        w.blocked_until = now + base * self._rng.uniform(0.5, 1.0)
        w.good_samples = 0

    def _begin_drain(self, w: Worker, now: float, budget: float) -> None:
        self._set_state(w, WorkerState.DRAINING, w.reason)
        w.clean_at = None
        if w.cfg.can_prove_drain:
            w.pending_incarnation = self._next_incarnation()
            w.state_deadline = now + budget
            self._effects.append(
                StartDrain(w.cfg.replica_id, w.incarnation, w.pending_incarnation, self.cfg.drain_grace)
            )
        else:
            streams = self.ledger.count(w.cfg.replica_id)
            w.pending_incarnation = None
            w.state_deadline = now + (self.cfg.drain_grace if streams else 0.0)

    def _begin_restart(self, w: Worker, now: float) -> None:
        if not w.cfg.can_restart:
            self._go_offline(w, now, "stop_cannot_be_proven")
            return
        self._set_state(w, WorkerState.RESTARTING, w.reason)
        w.clean_at = None
        w.pending_incarnation = self._next_incarnation()
        w.state_deadline = now + self.cfg.restart_budget
        self._effects.append(StartRestart(w.cfg.replica_id, w.incarnation, w.pending_incarnation))

    def _go_offline(self, w: Worker, now: float, reason: str) -> None:
        w.pending_incarnation = w.state_deadline = w.clean_at = None
        self._set_state(w, WorkerState.OFFLINE, reason)
        self._host.retire(w.cfg.replica_id, now, "retired_unknown")
        if self.all_offline:
            self._host.fail_queued(now, "no_recoverable_replica")

    def _silent_for(self, w: Worker, now: float) -> float:
        return now - min(w.health_at, w.telemetry.received_at if w.telemetry else w.health_at)

    def _next_incarnation(self) -> int:
        self._incarnation += 1
        return self._incarnation
