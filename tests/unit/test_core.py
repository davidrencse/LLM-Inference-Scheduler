from __future__ import annotations

import pytest

from scheduler.admission.limits import TenantConfig
from scheduler.core.config import Admission
from scheduler.core.types import (
    CancelLease,
    EventKind,
    LeaseStatus,
    RequestState,
    StartDrain,
    StartRestart,
    Telemetry,
    WorkerState,
)
from scheduler.policies import make_policy
from tests.helpers import Harness, make_request, policy_from


def deficit(h: Harness, tenant: str = "t0") -> float:
    return h.core.queue.tenant(tenant).deficit


def test_simultaneous_arrivals_never_exceed_the_cap():
    h = Harness(2, max_outstanding=3)
    for i in range(10):
        assert h.submit(f"q{i}") is None
    ds = h.pump()
    assert len(ds) == 6
    assert h.core.ledger.count("r0") == h.core.ledger.count("r1") == 3
    assert h.core.queue.count == 4


def test_terminal_releases_once_and_wakes_capacity():
    h = Harness(max_outstanding=1)
    lease = h.start("a")
    h.submit("b")
    assert h.pump() == []
    assert h.finish(lease)
    assert not h.finish(lease)
    assert h.core.late_events == 1
    assert h.core.ledger.released_total == 1
    assert h.core.ledger.tombstone(lease.key) == "terminal"
    assert len(h.pump()) == 1


def test_wrong_attempt_or_incarnation_changes_nothing():
    from dataclasses import replace

    h = Harness()
    lease = h.start("a")
    assert not h.finish(replace(lease, incarnation=lease.incarnation + 1))
    assert not h.finish(replace(lease, key=lease.key._replace(attempt=2)))
    assert len(h.core.ledger) == 1


def test_charge_and_reconcile_once():
    h = Harness(tenants=[TenantConfig("t0")])
    h.submit("a", n=100, cap=50)
    h.submit("b", n=100, cap=50)
    d, _ = h.pump()
    h.submit("keep", n=4000, cap=90)
    assert deficit(h) == 0
    assert d.lease.reserved_work == 100 + 8 * 50
    h.core.handoff(d.lease, h.now)
    h.finish(d.lease, tokens=10, cached=32)
    executed = (100 - 32) + 8 * 10
    assert deficit(h) == pytest.approx(d.lease.reserved_work - executed)
    h.finish(d.lease, tokens=10, cached=32)
    assert deficit(h) == pytest.approx(d.lease.reserved_work - executed)


def test_cancel_before_handoff_refunds_and_blocks_handoff():
    h = Harness()
    h.submit("a")
    (d,) = h.pump()
    h.core.cancel("a", h.now)
    assert len(h.core.ledger) == 0
    assert h.take(CancelLease) == []
    assert not h.core.handoff(d.lease, h.now)
    (t,) = h.terminals()
    assert t.state is RequestState.CANCELLED


def test_deadline_between_reservation_and_handoff():
    h = Harness()
    h.submit("a", deadline=h.now + 1.0)
    (d,) = h.pump()
    h.now += 1.0
    assert not h.core.handoff(d.lease, h.now)
    (t,) = h.terminals()
    assert (t.state, t.http_status) == (RequestState.EXPIRED, 504)
    assert len(h.core.ledger) == 0


def test_queued_request_expires_without_worker_action():
    h = Harness(max_outstanding=1)
    h.start("a")
    h.submit("b", deadline=h.now + 1.0)
    h.now += 1.0
    h.core.tick(h.now)
    assert [t.request_id for t in h.terminals()] == ["b"]
    assert h.core.queue.count == 0


def test_timeout_after_handoff_keeps_the_lease_until_confirmed():
    h = Harness()
    lease = h.start("a", deadline=h.now + 1.0)
    h.now += 1.0
    h.beat()
    h.core.tick(h.now)
    assert h.terminals()[0].state is RequestState.EXPIRED
    rec = h.core.ledger.get(lease.key)
    assert rec is not None and rec.status is LeaseStatus.CANCEL_REQUESTED
    assert len(h.take(CancelLease)) == 1
    assert h.event(EventKind.CANCEL_ACK, lease)
    assert len(h.core.ledger) == 0
    assert h.state() is WorkerState.READY


def test_unconfirmed_cancel_quarantines_then_drains():
    h = Harness(cancel_budget=5.0)
    h.start("a")
    h.core.cancel("a", h.now)
    h.advance(4.5)
    assert h.state() is WorkerState.READY
    h.advance(1.0)
    assert h.state() is WorkerState.DRAINING
    assert len(h.core.ledger) == 1
    (e,) = h.take(StartDrain)
    h.core.on_recovery(e, True, h.now, "boot0")
    assert len(h.core.ledger) == 0
    h.advance(1.5)
    assert h.state() is WorkerState.READY
    assert h.core.workers["r0"].incarnation == e.new_incarnation


def test_ambiguous_send_retains_lease_and_never_replays():
    h = Harness(2)
    lease = h.start("a")
    h.event(EventKind.AMBIGUOUS, lease)
    assert h.terminals()[0].state is RequestState.FAILED
    assert h.core.ledger.get(lease.key).status is LeaseStatus.UNCERTAIN
    assert h.state(lease.replica_id) is WorkerState.ISOLATED
    assert h.pump() == []
    assert len(h.take(CancelLease)) == 1
    h.event(EventKind.CANCEL_ACK, lease)
    assert h.state(lease.replica_id) is WorkerState.SUSPECT
    h.advance(3)
    assert h.state(lease.replica_id) is WorkerState.READY


def test_ambiguity_without_request_evidence_drains_or_restarts():
    h = Harness(confirm=False, drain=False, drain_grace=2.0)
    lost, healthy = h.start("a"), h.start("b")
    h.event(EventKind.AMBIGUOUS, lost)
    assert h.state() is WorkerState.DRAINING
    assert h.finish(healthy)
    h.advance(1.5)
    assert len(h.core.ledger) == 1 and h.take(StartRestart) == []
    h.advance(1.0)
    (e,) = h.take(StartRestart)
    assert len(h.core.ledger) == 1
    h.core.on_recovery(e, True, h.now, "boot1")
    assert h.core.ledger.tombstone(lost.key) == "process_terminated"


def test_partial_stream_failure_is_not_retried():
    h = Harness(2)
    lease = h.start("a")
    h.event(EventKind.TOKENS, lease, tokens=3)
    h.event(EventKind.AMBIGUOUS, lease)
    assert h.terminals()[0].state is RequestState.FAILED
    assert h.core.queue.count == 0


def test_unsent_is_retried_as_a_new_attempt_elsewhere():
    h = Harness(2, max_attempts=2)
    lease = h.start("a")
    h.event(EventKind.UNSENT, lease)
    assert h.state(lease.replica_id) is WorkerState.SUSPECT
    (d,) = h.pump()
    assert d.lease.key.attempt == 2 and d.lease.replica_id != lease.replica_id
    assert not h.finish(lease)
    h.core.handoff(d.lease, h.now)
    h.event(EventKind.UNSENT, d.lease)
    (t,) = h.terminals()
    assert (t.state, t.http_status) == (RequestState.FAILED, 503)


def test_unsent_claim_after_acknowledgement_is_ambiguous():
    h = Harness(2)
    lease = h.start("a")
    h.event(EventKind.STARTED, lease)
    h.event(EventKind.UNSENT, lease)
    assert h.terminals()[0].state is RequestState.FAILED
    assert h.core.queue.count == 0 and len(h.core.ledger) == 1
    assert h.state(lease.replica_id) is WorkerState.ISOLATED


def test_isolation_requeues_only_unsent_reservations():
    h = Harness(1)
    sent = h.start("a")
    h.submit("b")
    (reserved,) = h.pump()
    h.event(EventKind.AMBIGUOUS, sent)
    assert h.core.queue.count == 1
    assert not h.core.handoff(reserved.lease, h.now)
    assert h.core.clients["b"].request.attempt == 2


def test_one_stale_sample_only_suspends_assignment():
    h = Harness()
    h.advance(2.0, "r0")
    assert h.state() is WorkerState.SUSPECT
    h.submit("a")
    assert h.pump() == []
    h.advance(1.0)
    assert h.state() is WorkerState.READY
    assert len(h.pump()) == 1


def test_long_silence_isolates():
    h = Harness(isolate_after=10)
    h.advance(12, "r0")
    assert h.state() is WorkerState.DRAINING


def test_count_mismatch_needs_persistence():
    h = Harness(mismatch_samples=5, mismatch_grace=2.0)
    h.advance(1.5, running=1)
    assert h.state() is WorkerState.READY
    h.advance(0.5)
    h.advance(1.5, running=1)
    assert h.state() is WorkerState.READY
    h.advance(3.0, running=1)
    assert h.state() is WorkerState.DRAINING


def test_unexpected_reboot_isolates_and_clears_hints():
    h = Harness()
    h.core.index.learn("r0", (b"k",), h.now)
    h.boot["r0"] = "boot1"
    h.beat()
    assert h.state() is WorkerState.DRAINING
    assert h.core.index.size("r0") == 0


def test_startup_is_closed_until_proven_clean():
    h = Harness(ready=False)
    assert h.submit("a") is None
    h.advance(3)
    assert h.pump() == [] and h.state() is WorkerState.DRAINING
    (e,) = h.take(StartDrain)
    h.core.on_recovery(e, True, h.now, "boot0")
    assert h.pump() == []
    h.advance(1.5)
    assert len(h.pump()) == 1


def test_no_proof_leads_to_restart_then_offline_then_operator():
    h = Harness(ready=False, drain=False, drain_budget=1, startup_budget=1, restart_budget=2)
    h.submit("a")
    h.core.tick(h.now)
    (e,) = h.take(StartRestart)
    assert h.state() is WorkerState.RESTARTING
    h.advance(2.5)
    assert h.state() is WorkerState.OFFLINE
    (t,) = h.terminals()
    assert t.http_status == 503
    rejection = h.submit("b")
    assert rejection is not None and rejection.http_status == 503
    h.core.on_recovery(e, True, h.now)
    h.advance(5)
    assert h.state() is WorkerState.OFFLINE
    assert h.core.operator_recover("r0", h.now)
    h.core.tick(h.now)
    (e2,) = h.take(StartRestart)
    h.core.on_recovery(e2, True, h.now, "boot0")
    h.advance(1.5)
    assert h.state() is WorkerState.READY


def test_unstoppable_worker_retires_leases_only_when_offline():
    h = Harness(restart=False, cancel_budget=1, drain_budget=2)
    lease = h.start("a")
    h.event(EventKind.AMBIGUOUS, lease)
    h.advance(2.5)
    assert h.state() is WorkerState.DRAINING and len(h.core.ledger) == 1
    h.advance(2.0)
    assert h.state() is WorkerState.OFFLINE
    assert h.core.ledger.tombstone(lease.key) == "retired_unknown"
    assert not h.finish(lease)


def test_late_events_of_an_old_incarnation_are_fenced():
    h = Harness()
    lease = h.start("a")
    h.event(EventKind.AMBIGUOUS, lease)
    h.advance(6)
    (e,) = h.take(StartDrain)
    h.core.on_recovery(e, True, h.now, "boot0")
    h.advance(1.5)
    new = h.start("b")
    assert not h.event(EventKind.TOKENS, lease, tokens=1)
    assert new.incarnation > lease.incarnation


def test_preemption_shrinks_the_cap_with_hysteresis():
    h = Harness(max_outstanding=16, cap_cooldown=5, cap_grow_after=10)
    w = h.core.workers["r0"]

    def preempt(total: float) -> None:
        h.core.on_telemetry(
            Telemetry("r0", h.now, "m", running=0, waiting=0, preemptions_total=total, boot_id="boot0"), h.now
        )

    preempt(0)
    preempt(1)
    assert w.cap == 12
    preempt(2)
    assert w.cap == 12
    h.advance(9)
    preempt(2)
    assert w.cap == 12
    h.advance(2)
    preempt(2)
    assert w.cap == 13


def test_admission_errors_and_bounds():
    h = Harness(
        tenants=[TenantConfig("t0", max_queued=2), TenantConfig("t1", requests_per_second=0.1, burst_seconds=1)],
        ready=False,
        context_limit=200,
        max_queued=3,
    )
    assert h.submit("big", n=190, cap=11).http_status == 400
    assert h.submit("x", tenant="nobody").http_status == 401
    assert h.submit("late", deadline=h.now).http_status == 504
    assert h.submit("a") is None
    assert h.submit("a").http_status == 409
    assert h.submit("b") is None
    assert h.submit("c").reason == "tenant_queue_quota"
    assert h.submit("d", tenant="t1") is None
    assert h.submit("e", tenant="t1").reason == "queue_full"


def test_rate_quota():
    h = Harness(tenants=[TenantConfig("t0", tokens_per_second=20, burst_seconds=10)])
    assert h.submit("a") is None
    assert h.submit("b").reason == "tenant_rate_quota"
    h.advance(8)
    assert h.submit("b") is None


def test_tenant_outstanding_cap_does_not_block_others():
    h = Harness(tenants=[TenantConfig("t0", max_outstanding=1), TenantConfig("t1")])
    for i in range(3):
        h.submit(f"a{i}")
        h.submit(f"b{i}", tenant="t1")
    assert sorted(d.request.tenant_id for d in h.pump()) == ["t0", "t1", "t1", "t1"]


def test_known_kv_capacity_is_respected():
    h = Harness()
    h.core.on_telemetry(
        Telemetry("r0", h.now, "m", running=0, waiting=0, kv_capacity_tokens=300, boot_id="boot0"), h.now
    )
    for i in range(3):
        h.submit(f"q{i}")
    assert len(h.pump()) == 2


def test_model_mismatch_is_never_eligible():
    h = Harness()
    h.core.on_telemetry(Telemetry("r0", h.now, "other", boot_id="boot0"), h.now)
    h.submit("a")
    assert h.pump() == []


def test_batches_are_bounded_and_request_continuation():
    h = Harness(dispatch_batch=4)
    for i in range(10):
        h.submit(f"q{i}")
    assert h.core.pump(h.now) is True
    assert len(h.core.ledger) == 4


def test_infeasible_default_dispatches_and_variant_rejects():
    for admission, dispatched in (
        (Admission.DISPATCH, 1),
        (Admission.REJECT_INFEASIBLE, 0),
        ("reject_infeasible", 0),
    ):
        h = Harness(policy=make_policy("joint_feasibility"), admission=admission, context_limit=100_000)
        h.submit("a", n=50_000)
        assert len(h.pump()) == dispatched
        if not dispatched:
            assert h.terminals()[0].reason == "predicted_infeasible"


def test_policies_see_an_immutable_ledger_view():
    seen = []
    h = Harness(2, policy=policy_from(lambda cs: seen.append([c.snapshot.outstanding for c in cs]) or cs[0]))
    for i in range(3):
        h.submit(f"q{i}")
    h.pump()
    assert seen == [[0, 0], [1, 0], [2, 0]]


def test_timers_and_tombstones_stay_bounded():
    h = Harness(tombstone_ttl=5.0)
    for i in range(500):
        lease = h.start(f"q{i}")
        h.finish(lease)
        h.advance(0.1, step=0.1)
    assert len(h.core._timers) < 100
    assert h.core.ledger.tombstone_count <= 52
    h.advance(6)
    assert h.core.ledger.tombstone_count == 0


def test_shutdown_ends_every_client():
    h = Harness(max_outstanding=1)
    h.start("a")
    h.submit("b")
    h.core.shutdown(h.now)
    assert len(h.terminals()) == 2
    assert h.core.submit(make_request("c", arrival=h.now), h.now).reason == "shutting_down"
