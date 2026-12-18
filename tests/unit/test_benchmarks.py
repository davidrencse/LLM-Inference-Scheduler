from __future__ import annotations

import pytest

from benchmarks.metrics import (
    Guardrails,
    Window,
    gain_ceiling,
    jain,
    paired_interval,
    passes,
    relative_gain,
    summarize,
    sustainable_rate,
    tpot,
    verdict,
)
from scheduler.core.types import SLOClass
from workloads.results import ClientResult

SLOS = {"c": SLOClass("c", 1.0, 0.05, 10.0)}


def result(**kw) -> ClientResult:
    base = {
        "index": 0,
        "tenant_id": "t",
        "slo_class": "c",
        "planned_at": 1.0,
        "sent_at": 1.0,
        "input_tokens": 10,
        "output_cap": 100,
        "first_at": 1.5,
        "last_at": 1.9,
        "end_at": 2.0,
        "tokens": 11,
        "frames": 11,
        "engine_tokens": 11,
        "success": True,
        "admitted": True,
        "reason": "stop",
    }
    return ClientResult(**{**base, **kw})


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "good"),
        ({"first_at": 2.1, "last_at": 2.2, "end_at": 2.3}, "slo:ttft"),
        ({"last_at": 2.1, "end_at": 2.2}, "slo:tpot"),
        ({"end_at": 11.5}, "slo:deadline"),
        ({"tokens": 0, "engine_tokens": 0, "first_at": None, "last_at": None}, "zero_tokens"),
        ({"tokens": 1, "engine_tokens": 1, "last_at": 1.5}, "good"),
        ({"engine_tokens": 12}, "unmeasurable"),
        ({"count_verified": False}, "unmeasurable"),
        ({"success": False, "reason": "deadline_exceeded"}, "deadline_exceeded"),
        ({"success": False, "admitted": False, "reason": "queue_full"}, "rejected:queue_full"),
        ({"success": False, "reason": "missing_terminal"}, "missing_terminal"),
    ],
)
def test_verdicts(change, expected):
    assert verdict(result(**change), SLOS["c"]) == expected


def test_tpot_uses_token_counts_not_frames():
    r = result(tokens=9, frames=3, first_at=1.0, last_at=1.4)
    assert tpot(r) == pytest.approx(0.05)
    assert tpot(result(tokens=1)) is None
    assert tpot(result(tokens=5, first_at=1.0, last_at=1.0)) == 0


def test_goodput_keeps_failures_in_the_denominator_and_ignores_other_windows():
    rows = [
        result(),
        result(success=False, admitted=False, reason="queue_full"),
        result(success=False, reason="unresolved", end_at=None),
        result(planned_at=100.0),
        result(planned_at=0.5),
    ]
    s = summarize(rows, SLOS, Window(1.0, 10.0))
    assert s["offered"] == 3 and s["admitted"] == 2 and s["good"] == 1
    assert s["goodput"] == pytest.approx(0.1)
    assert s["attainment"] == pytest.approx(1 / 3)


def test_gain_ceiling_and_zero_baseline():
    assert gain_ceiling(0.95) == pytest.approx(0.0526, abs=1e-4)
    assert gain_ceiling(1 / 1.10) == pytest.approx(0.10)
    assert gain_ceiling(0.0) is None
    assert relative_gain(0.0, 3.0) is None
    assert relative_gain(2.0, 3.0) == pytest.approx(0.5)


def test_paired_interval_uses_pairs():
    i = paired_interval([1, 10, 100], [2, 11, 101])
    assert i["mean"] == i["low"] == i["high"] == 1
    with pytest.raises(ValueError):
        paired_interval([1], [1, 2])


def test_sustainable_rate_brackets_and_censoring():
    r = sustainable_rate({1: True, 2: False, 3: True, 4: False})
    assert (r["rate"], r["next_failing_rate"], r["non_monotonic"]) == (3, 4, True)
    assert sustainable_rate({1: True, 2: True})["censored"] == "all_pass"
    none = sustainable_rate({1: False, 2: False})
    assert none["censored"] == "all_fail" and none["rate"] is None


def test_guardrails():
    s = {
        "attainment": 0.96,
        "rejection_rate": 0.0,
        "attainment_by_class": {"a": 1.0, "b": 0.92},
        "attainment_by_tenant": {"t": 0.96},
    }
    assert passes([s], Guardrails())
    assert not passes([{**s, "attainment_by_class": {"a": 1.0, "b": 0.5}}], Guardrails())
    assert not passes([{**s, "rejection_rate": 0.2}], Guardrails())


def test_jain():
    assert jain([1, 1, 1]) == pytest.approx(1)
    assert jain([1, 0]) == pytest.approx(0.5)
    assert jain([0, 0]) is None
