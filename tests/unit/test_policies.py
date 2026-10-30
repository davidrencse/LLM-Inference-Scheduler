from __future__ import annotations

import pytest

from scheduler.core.types import SLOClass
from scheduler.policies import RoutingContext, make_policy
from scheduler.policies.adaptive import WeightedScore, joint_score
from tests.helpers import make_candidate, make_request

CTX = RoutingContext(now=10.0, sequence=0, replica_count=4)


def pick(policy, candidates, request=None, ctx=CTX):
    return policy.select(request or make_request(cap=10), candidates, ctx)


def test_feasible_candidate_beats_a_lower_latency_violation():
    a = make_candidate(0, ttft=0.2, tpot=0.055)
    b = make_candidate(1, ttft=0.9, tpot=0.045)
    r = make_request(cap=10)
    assert joint_score(r, a, 10.0, 0).latency == pytest.approx(1.30)
    assert joint_score(r, b, 10.0, 0).latency == pytest.approx(1.80)
    choice = pick(make_policy("joint_feasibility"), [a, b])
    assert choice.candidate is b and choice.predicted_feasible is True
    original = WeightedScore()
    assert original.score(r, a, 10.0) == pytest.approx(1.40)
    assert original.score(r, b, 10.0) == pytest.approx(1.80)
    assert pick(original, [a, b]).candidate is a


def test_cached_busy_versus_cold_idle():
    policy = make_policy("joint_feasibility")
    cold = make_candidate(1, ttft=0.4, tpot=0.035)
    assert pick(policy, [make_candidate(0, ttft=0.9, tpot=0.05), cold]).candidate is cold
    warm = make_candidate(0, ttft=0.15, tpot=0.035)
    assert pick(policy, [warm, cold]).candidate is warm


def test_all_infeasible_ranks_by_violation():
    a = make_candidate(0, ttft=1.1, tpot=0.075)
    b = make_candidate(1, ttft=1.4, tpot=0.045)
    choice = pick(make_policy("joint_feasibility"), [a, b])
    assert choice.predicted_feasible is False
    assert choice.candidate is b


def test_deadline_can_be_the_only_violation():
    slo = SLOClass("c", 10.0, 1.0, 5.0)
    r = make_request(cap=100, slo=slo)
    slow = make_candidate(0, ttft=0.1, tpot=0.06)
    fast = make_candidate(1, ttft=2.0, tpot=0.02)
    assert not joint_score(r, slow, 10.0, 0).feasible
    assert pick(make_policy("joint_feasibility"), [slow, fast], r).candidate is fast


def test_one_token_cap_ignores_tpot():
    r = make_request(cap=1)
    a = make_candidate(0, ttft=0.2, tpot=5.0)
    s = joint_score(r, a, 10.0, 0)
    assert s.feasible and s.latency == pytest.approx(0.2)
    assert WeightedScore().score(r, a, 10.0) == pytest.approx(0.2)


def test_queue_time_counts_towards_ttft():
    r = make_request(cap=10, arrival=9.5)
    assert joint_score(r, make_candidate(0, ttft=0.6), 10.0, 0).feasible is False


def test_ties_prefer_fewer_outstanding_then_rotate():
    policy = make_policy("joint_feasibility")
    a, b = make_candidate(0, outstanding=3), make_candidate(1, outstanding=1)
    assert pick(policy, [a, b]).candidate is b
    same = [make_candidate(i) for i in range(4)]
    seen = [pick(policy, same, ctx=RoutingContext(10.0, s, 4)).candidate.snapshot.replica_id for s in range(8)]
    assert seen == ["r0", "r1", "r2", "r3"] * 2


def test_hybrid_uses_an_additive_tolerance():
    policy = make_policy("hybrid", delta=0.5, work_ref=1000)
    idle = make_candidate(0, work=0)
    near = make_candidate(1, work=500, hit=64, q=0.9)
    far = make_candidate(2, work=501, hit=640, q=1.0)
    assert pick(policy, [idle, near, far]).candidate is near


def test_hybrid_without_hints_is_least_work():
    cs = [make_candidate(0, work=300), make_candidate(1, work=100), make_candidate(2, work=200)]
    assert pick(make_policy("hybrid"), cs).candidate is cs[1]


def test_hybrid_discounts_uncertain_hits():
    sure, unsure = make_candidate(0, hit=100, q=0.9), make_candidate(1, hit=160, q=0.5)
    assert pick(make_policy("hybrid"), [unsure, sure]).candidate is sure


def test_shortest_queue_never_adds_the_ledger_to_the_gauges():
    a = make_candidate(0, running=3, waiting=1, since=0, outstanding=9)
    b = make_candidate(1, running=2, waiting=0, since=3, outstanding=1)
    assert pick(make_policy("shortest_queue"), [a, b]).candidate is a
    unknown = make_candidate(2, running=None, outstanding=2)
    assert pick(make_policy("shortest_queue"), [a, unknown]).candidate is unknown


def test_longest_prefix_and_random_are_deterministic():
    cs = [make_candidate(0, hit=16, q=1), make_candidate(1, hit=32, q=1, work=9e9)]
    assert pick(make_policy("longest_prefix"), cs).candidate is cs[1]
    policy = make_policy("random")
    runs = [[pick(policy, cs, ctx=RoutingContext(0, s, 2, 7)).candidate.index for s in range(50)]] * 2
    assert runs[0] == runs[1] and set(runs[0]) == {0, 1}


def test_optional_risk_terms_only_reorder_when_weighted():
    a, b = make_candidate(0, ttft=0.1, kv=0.9), make_candidate(1, ttft=0.2, kv=0.0)
    assert pick(make_policy("joint_feasibility"), [a, b]).candidate is a
    assert pick(make_policy("joint_feasibility", pressure_weight=1.0), [a, b]).candidate is b


def test_invalid_policy_settings_are_refused():
    with pytest.raises(ValueError):
        make_policy("nope")
    with pytest.raises(ValueError):
        make_policy("hybrid", delta=-1)
    with pytest.raises(ValueError):
        make_policy("weighted", a=-1)
