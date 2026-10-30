from __future__ import annotations

import pytest

from scheduler.admission.drr import DeficitRoundRobin, QueuedItem
from tests.helpers import make_request


def item(rid: str, tenant: str, charge: float) -> QueuedItem:
    return QueuedItem(make_request(rid, tenant=tenant), charge, 0.0)


def test_large_head_dispatches_through_logical_rounds_without_new_traffic():
    drr = DeficitRoundRobin({"a": 1}, 100, 10_000, 1000)
    drr.enqueue(item("big", "a", 1000))
    chosen = drr.select(lambda _: True)
    assert chosen is not None and chosen.request.request_id == "big"
    assert drr.tenant("a").deficit == 1000
    drr.charge(chosen)
    assert drr.tenant("a").deficit == 0
    assert drr.count == 0


def test_blocked_heads_do_not_spin_and_gain_no_credit():
    drr = DeficitRoundRobin({"a": 1, "b": 1}, 100, 10_000, 1000)
    drr.enqueue(item("x", "a", 1000))
    drr.enqueue(item("y", "b", 1000))
    before = drr.scans
    assert drr.select(lambda _: False) is None
    assert drr.scans - before == 2
    assert drr.tenant("a").deficit == drr.tenant("b").deficit == 0


def test_capacity_blocked_tenant_is_skipped_but_keeps_bounded_deficit():
    drr = DeficitRoundRobin({"a": 1, "b": 1}, 100, 500, 1000)
    drr.enqueue(item("blocked", "a", 400))
    for i in range(20):
        drr.enqueue(item(f"b{i}", "b", 100))
    for _ in range(20):
        chosen = drr.select(lambda i: i.request.tenant_id == "b")
        assert chosen is not None
        drr.charge(chosen)
    assert drr.tenant("a").deficit == 500
    chosen = drr.select(lambda _: True)
    assert chosen is not None and chosen.request.request_id == "blocked"


def test_debt_delays_a_tenant_and_is_bounded():
    drr = DeficitRoundRobin({"a": 1, "b": 1}, 100, 10_000, 300)
    drr.adjust("a", -100_000)
    assert drr.tenant("a").deficit == -300
    for i in range(6):
        drr.enqueue(item(f"a{i}", "a", 100))
        drr.enqueue(item(f"b{i}", "b", 100))
    order = []
    for _ in range(6):
        chosen = drr.select(lambda _: True)
        assert chosen is not None
        order.append(chosen.request.tenant_id)
        drr.charge(chosen)
    assert order[:3] == ["b", "b", "b"]
    assert "a" in order


def test_idle_tenant_loses_credit_but_keeps_debt():
    drr = DeficitRoundRobin({"a": 1}, 100, 10_000, 300)
    drr.enqueue(item("x", "a", 150))
    chosen = drr.select(lambda _: True)
    assert chosen is not None
    drr.charge(chosen)
    assert drr.tenant("a").deficit == 0
    drr.adjust("a", 500)
    assert drr.tenant("a").deficit == 0
    drr.adjust("a", -200)
    assert drr.tenant("a").deficit == -200


def test_weights_divide_heterogeneous_work():
    drr = DeficitRoundRobin({"a": 3, "b": 1}, 100, 10_000, 1000)
    work = {"a": 0.0, "b": 0.0}
    n = 0

    def refill(tenant: str) -> None:
        nonlocal n
        while len(drr.tenant(tenant).items) < 2:
            n += 1
            drr.enqueue(item(f"r{n}", tenant, 700 if tenant == "a" else 90))

    for _ in range(3000):
        refill("a")
        refill("b")
        chosen = drr.select(lambda _: True)
        assert chosen is not None
        work[chosen.request.tenant_id] += chosen.charge
        drr.charge(chosen)
    assert work["a"] / work["b"] == pytest.approx(3.0, rel=0.02)


def test_uncoverable_charge_is_refused():
    drr = DeficitRoundRobin({"a": 1}, 100, 500, 0)
    with pytest.raises(ValueError):
        drr.enqueue(item("x", "a", 501))
