from __future__ import annotations

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from scheduler.admission.limits import TenantConfig
from scheduler.cache.index import PrefixIndex
from scheduler.core.lifecycle import TERMINAL
from scheduler.core.types import (
    CancelLease,
    ClientTerminal,
    Dispatch,
    EventKind,
    StartDrain,
    StartRestart,
    WorkerState,
)
from tests.helpers import Harness


class SchedulerMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.h = Harness(
            3,
            tenants=[TenantConfig("t0", max_outstanding=5), TenantConfig("t1", weight=2)],
            max_outstanding=4,
            max_queued=12,
            cancel_budget=1.0,
            drain_budget=3.0,
            drain_grace=0.5,
            restart_budget=5.0,
            isolate_after=4.0,
            quantum=50,
            debt_floor=500,
        )
        self.n = 0
        self.admitted: set[str] = set()
        self.ended: set[str] = set()
        self.pending: list[Dispatch] = []
        self.sent: list[Dispatch] = []
        self.handed: set[str] = set()
        self.recoveries: list[StartDrain | StartRestart] = []

    def sync(self) -> None:
        self.pending += self.h.take(Dispatch)
        self.recoveries += self.h.take(StartDrain) + self.h.take(StartRestart)
        self.h.take(CancelLease)
        for t in self.h.take(ClientTerminal):
            assert t.request_id not in self.ended
            assert t.state in TERMINAL
            self.ended.add(t.request_id)

    @rule(tenant=st.sampled_from(["t0", "t1"]), n=st.integers(1, 2000), cap=st.integers(1, 500))
    def submit(self, tenant, n, cap):
        self.n += 1
        rid = f"q{self.n}"
        if self.h.submit(rid, tenant=tenant, n=n, cap=cap) is None:
            self.admitted.add(rid)
        self.sync()

    @rule()
    def pump(self):
        while self.h.core.pump(self.h.now):
            pass
        self.sync()
        core = self.h.core
        for item in core.queue.heads():
            assert not (core._tenant_has_room(item) and core._eligible(item, self.h.now))

    @precondition(lambda self: self.pending)
    @rule(data=st.data())
    def handoff(self, data):
        d = self.pending.pop(data.draw(st.integers(0, len(self.pending) - 1)))
        if self.h.core.handoff(d.lease, self.h.now):
            assert self.h.now < d.lease.deadline
            assert d.request.request_id not in self.handed or d.lease.key.attempt > 1
            self.handed.add(d.request.request_id)
            self.sent.append(d)
        self.sync()

    @precondition(lambda self: self.sent)
    @rule(data=st.data(), kind=st.sampled_from(list(EventKind)))
    def event(self, data, kind):
        d = data.draw(st.sampled_from(self.sent))
        live = self.h.core.ledger.get(d.lease.key, d.lease.incarnation)
        applied = (
            self.h.finish(d.lease)
            if kind is EventKind.TERMINAL
            else self.h.event(kind, d.lease, tokens=2 if kind is EventKind.TOKENS else 0)
        )
        assert applied == (live is not None)
        self.sync()

    @precondition(lambda self: self.admitted)
    @rule(data=st.data())
    def cancel(self, data):
        self.h.core.cancel(data.draw(st.sampled_from(sorted(self.admitted))), self.h.now)
        self.sync()

    @rule(seconds=st.sampled_from([0.1, 1.0, 5.0, 31.0]), silent=st.sampled_from(["", "r0", "r1"]))
    def advance(self, seconds, silent):
        self.h.advance(seconds, silent)
        self.sync()

    @precondition(lambda self: self.recoveries)
    @rule(proven=st.booleans())
    def recover(self, proven):
        e = self.recoveries.pop(0)
        self.h.core.on_recovery(e, proven, self.h.now, "boot0")
        self.sync()

    @rule(r=st.sampled_from(["r0", "r1", "r2"]))
    def operator(self, r):
        self.h.core.operator_recover(r, self.h.now)
        self.sync()

    @invariant()
    def conserved(self):
        core = self.h.core
        assert core.ledger.reserved_total == core.ledger.released_total + len(core.ledger)
        assert self.ended | set(core.clients) == self.admitted
        assert not self.ended & set(core.clients)
        assert core.queue.count == sum(c.lease is None for c in core.clients.values())
        assert core.queue.count <= core.cfg.max_queued + 3 * core.cfg.max_outstanding
        for w in core.workers.values():
            rid = w.cfg.replica_id
            assert core.ledger.count(rid) <= core.cfg.max_outstanding
            assert core.ledger.load(rid).count == core.ledger.count(rid)
            assert w.state is not WorkerState.OFFLINE or core.ledger.count(rid) == 0
        for q in core.queue.tenants():
            assert -core.queue.debt_floor <= q.deficit <= core.queue.deficit_cap
            assert q.items or q.deficit <= 0


TestScheduler = SchedulerMachine.TestCase
TestScheduler.settings = settings(max_examples=150, stateful_step_count=60, deadline=None)


class IndexMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.index = PrefixIndex(1, ttl=10, max_blocks=12)
        self.now = 0.0

    @staticmethod
    def chain(path: list[int]) -> tuple[bytes, ...]:
        return tuple(bytes(path[: i + 1]) for i in range(len(path)))

    paths = st.lists(st.integers(0, 1), min_size=1, max_size=15)

    @rule(path=paths, dt=st.floats(0, 6))
    def learn(self, path, dt):
        self.now += dt
        self.index.learn("r", self.chain(path), self.now)
        assert self.index.size("r") <= 12

    @rule(path=paths, dt=st.floats(0, 6))
    def lookup_matches_a_linear_walk(self, path, dt):
        self.now += dt
        blocks, n = self.index._blocks.get("r", {}), 0
        for key in self.chain(path):
            if key not in blocks or self.now - blocks[key] > 10:
                break
            n += 1
        assert self.index.lookup("r", self.chain(path), 1000, self.now).tokens == n


TestIndex = IndexMachine.TestCase
