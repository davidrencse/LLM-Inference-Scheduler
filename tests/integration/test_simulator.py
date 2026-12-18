from __future__ import annotations

from dataclasses import replace

import pytest

from benchmarks.metrics import Window, summarize
from scheduler.admission.limits import TenantConfig
from scheduler.core.types import SLOClass, WorkerState
from scheduler.policies import POLICIES, make_policy
from sim.cluster import Fault, SimCluster, SimConfig
from sim.engine import EngineConfig
from workloads.generators import ClassMix, WorkloadSpec, generate, load_trace, save_trace

SLOS = {"c": SLOClass("c", 1.0, 0.05, 20.0)}
MIX = (ClassMix("c", 1.0, 200, 0.6, 60, 0.6, 200, 1500),)
SPEC = WorkloadSpec("w", MIX, prefix="skewed", prefix_tokens=512)


def run(trace, policy="hybrid", faults=(), tenants=("t0",), **cfg):
    cluster = SimCluster(
        SimConfig(**cfg), make_policy(policy), SLOS, [TenantConfig(t) for t in tenants], faults=faults
    )
    return cluster.run(trace)


def test_traces_are_seeded_and_round_trip(tmp_path):
    a = generate(SPEC, 10, 20, 7)
    assert a == generate(SPEC, 10, 20, 7) != generate(SPEC, 10, 20, 8)
    save_trace(a, tmp_path / "t.jsonl")
    assert load_trace(tmp_path / "t.jsonl") == a


@pytest.mark.parametrize("arrival", ["poisson", "bursty"])
def test_offered_rate(arrival):
    n = len(generate(replace(SPEC, arrival=arrival, prefix="none"), 50, 400, 1))
    assert n / 400 == pytest.approx(50, rel=0.1)


def test_shift_changes_prefix_groups():
    trace = generate(replace(SPEC, shift_at=10.0), 20, 20, 1)
    before = {i.prefix_group for i in trace if i.planned_at < 10}
    after = {i.prefix_group for i in trace if i.planned_at >= 10}
    assert before and after and not before & after


@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_replay_is_deterministic(policy):
    trace = generate(SPEC, 15, 15, 3)
    first, second = run(trace, policy), run(trace, policy)
    assert first.results == second.results
    assert len(first.results) == len(trace) and len(first.core.ledger) == 0
    assert all(r.success for r in first.results)


def test_hidden_output_length_does_not_change_the_first_decisions():
    trace = generate(SPEC, 200, 0.2, 3)
    longer = [replace(i, true_output=i.true_output + 50) for i in trace]

    def choices(t):
        rows = sorted(run(t, "joint_feasibility").traces, key=lambda r: str(r.get("request")))
        return [(r["request"], r["replica"], r["reserved_work"]) for r in rows if r["kind"] == "lease"]

    assert choices(trace) == choices(longer)


@pytest.mark.parametrize("kind", ["crash", "telemetry_loss", "ambiguous"])
def test_faults_conserve_requests_and_recover(kind):
    trace = generate(SPEC, 20, 40, 5)
    report = run(trace, faults=[Fault(5.0, 0, kind)], replicas=2, core={"drain_budget": 5.0})
    assert len(report.results) == len(trace)
    assert len(report.core.ledger) == 0 and not report.core.clients
    assert report.core.workers["r0"].state is WorkerState.READY
    assert report.core.ledger.reserved_total == report.core.ledger.released_total
    lost = [r for r in report.results if r.reason == "upstream_uncertain"]
    assert (len(lost) > 0) == (kind != "telemetry_loss")


def test_single_replica_outage_rejects_or_expires_but_never_hangs():
    trace = generate(SPEC, 5, 30, 5)
    report = run(trace, faults=[Fault(2.0, 0, "crash")], replicas=1, can_restart=False, can_prove_drain=False)
    assert report.core.workers["r0"].state is WorkerState.OFFLINE
    assert all(r.end_at is not None for r in report.results)


def test_abandoned_requests_release_engine_work():
    trace = generate(replace(SPEC, abandon_share=0.5), 20, 20, 5)
    report = run(trace)
    assert any(r.reason == "client_disconnect" for r in report.results)
    assert len(report.core.ledger) == 0 and not any(e.busy for e in report.engines)


def test_memory_stress_preempts_and_shrinks_caps():
    engine = EngineConfig(kv_tokens=4000, max_sequences=32)
    report = run(generate(SPEC, 12, 20, 5), engine=engine, replicas=1)
    assert report.engines[0].preemptions > 0
    assert report.core.workers["r0"].cap < 32
    assert len(report.core.ledger) == 0


def test_overload_keeps_offered_arrivals_in_the_denominator():
    trace = generate(SPEC, 80, 15, 5)
    report = run(trace, replicas=1, core={"max_queued": 50})
    s = summarize(report.results, SLOS, Window(SimConfig().warm_start, 15))
    assert s["offered"] == len(trace)
    assert s["rejection_rate"] > 0.3 and s["attainment"] < 0.5
    assert sum(s["verdicts"].values()) == len(trace)


def test_simulated_reuse_needs_the_engine_cache():
    trace = generate(SPEC, 10, 15, 5)
    on, off = run(trace), run(trace, engine=EngineConfig(prefix_cache=False))
    assert sum(e.hit_tokens for e in on.engines) > 0
    assert sum(e.hit_tokens for e in off.engines) == 0
