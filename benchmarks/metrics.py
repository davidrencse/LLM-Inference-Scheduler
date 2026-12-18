from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from scheduler.core.types import SLOClass
from workloads.results import ClientResult


@dataclass(frozen=True, slots=True)
class Window:
    start: float
    seconds: float

    def holds(self, r: ClientResult) -> bool:
        return self.start <= r.planned_at < self.start + self.seconds


def ttft(r: ClientResult) -> float | None:
    return None if r.first_at is None else r.first_at - r.sent_at


def tpot(r: ClientResult) -> float | None:
    if r.tokens < 2 or r.first_at is None or r.last_at is None:
        return None
    return (r.last_at - r.first_at) / (r.tokens - 1)


def verdict(r: ClientResult, slo: SLOClass) -> str:
    if not r.success:
        return r.reason if r.admitted else f"rejected:{r.reason}"
    if r.tokens == 0:
        return "zero_tokens"
    if not r.count_verified or (r.engine_tokens is not None and r.engine_tokens != r.tokens):
        return "unmeasurable"
    first, per_token = ttft(r), tpot(r)
    if first is None or r.end_at is None:
        return "unmeasurable"
    if first > slo.ttft_budget:
        return "slo:ttft"
    if per_token is not None and per_token > slo.tpot_budget:
        return "slo:tpot"
    if r.end_at - r.sent_at > slo.deadline:
        return "slo:deadline"
    return "good"


def quantile(values: Sequence[float], q: float) -> float | None:
    return float(np.quantile(values, q)) if values else None


def jain(shares: Sequence[float]) -> float | None:
    total = sum(x * x for x in shares)
    return sum(shares) ** 2 / (len(shares) * total) if total else None


def summarize(results: Sequence[ClientResult], slos: Mapping[str, SLOClass], window: Window) -> dict[str, Any]:
    rows = [r for r in results if window.holds(r)]
    verdicts = [verdict(r, slos[r.slo_class]) for r in rows]
    good = verdicts.count("good")
    done = [r for r in rows if r.success]
    firsts = [t for r in done if (t := ttft(r)) is not None]
    rates = [t for r in done if (t := tpot(r)) is not None]
    e2e = [r.end_at - r.sent_at for r in done if r.end_at is not None]
    tokens = sum(r.tokens for r in rows)
    frames = sum(r.frames for r in rows)
    cached = [(r.cached_tokens, r.input_tokens) for r in done if r.cached_tokens is not None]

    def attainment(key: Callable[[ClientResult], str]) -> dict[str, float]:
        total: Counter[str] = Counter(key(r) for r in rows)
        ok = Counter(key(r) for r, v in zip(rows, verdicts, strict=True) if v == "good")
        return {k: ok[k] / n for k, n in sorted(total.items())}

    return {
        "offered": len(rows),
        "admitted": sum(r.admitted for r in rows),
        "completed": len(done),
        "good": good,
        "goodput": good / window.seconds,
        "attainment": good / len(rows) if rows else None,
        "rejection_rate": sum(not r.admitted for r in rows) / len(rows) if rows else None,
        "verdicts": dict(sorted(Counter(verdicts).items())),
        "attainment_by_class": attainment(lambda r: r.slo_class),
        "attainment_by_tenant": attainment(lambda r: r.tenant_id),
        "completed_per_second": len(done) / window.seconds,
        "output_tokens_per_second": tokens / window.seconds,
        "input_tokens_per_second": sum(r.input_tokens for r in done) / window.seconds,
        **{f"ttft_p{int(q * 100)}": quantile(firsts, q) for q in (0.5, 0.95, 0.99)},
        **{f"tpot_p{int(q * 100)}": quantile(rates, q) for q in (0.5, 0.95, 0.99)},
        **{f"e2e_p{int(q * 100)}": quantile(e2e, q) for q in (0.5, 0.95, 0.99)},
        "coalesced_share": 1 - frames / tokens if tokens else None,
        "engine_cache_reuse": sum(c for c, _ in cached) / sum(p for _, p in cached) if cached else None,
        "send_lag_p99": quantile([r.sent_at - r.planned_at for r in rows], 0.99),
    }


def relative_gain(baseline: float, candidate: float) -> float | None:
    return None if baseline <= 0 else candidate / baseline - 1


def gain_ceiling(attainment: float) -> float | None:
    if not 0 <= attainment <= 1:
        raise ValueError("attainment must be within [0, 1]")
    return None if attainment == 0 else 1 / attainment - 1


def paired_interval(
    baseline: Sequence[float], candidate: Sequence[float], *, confidence: float = 0.95, draws: int = 10_000
) -> dict[str, float]:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired runs are required")
    diff = np.asarray(candidate, float) - np.asarray(baseline, float)
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(axis=1)
    tail = (1 - confidence) / 2
    return {
        "mean": float(diff.mean()),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1 - tail)),
        "pairs": float(len(diff)),
    }


@dataclass(frozen=True, slots=True)
class Guardrails:
    attainment: float = 0.95
    max_rejection: float = 0.05
    min_class_attainment: float = 0.90
    min_tenant_attainment: float = 0.85


def passes(summaries: Sequence[Mapping[str, Any]], g: Guardrails) -> bool:
    def mean(values: Sequence[float]) -> float:
        return sum(values) / len(values)

    def worst(field: str) -> float:
        names = {n for s in summaries for n in s[field]}
        return min(mean([s[field][n] for s in summaries if n in s[field]]) for n in names)

    return (
        mean([s["attainment"] for s in summaries]) >= g.attainment
        and mean([s["rejection_rate"] for s in summaries]) <= g.max_rejection
        and worst("attainment_by_class") >= g.min_class_attainment
        and worst("attainment_by_tenant") >= g.min_tenant_attainment
    )


def sustainable_rate(outcomes: Mapping[float, bool]) -> dict[str, Any]:
    rates = sorted(outcomes)
    ok = [r for r in rates if outcomes[r]]
    best = max(ok) if ok else None
    failed_above = [r for r in rates if not outcomes[r] and (best is None or r > best)]
    return {
        "rate": best,
        "next_failing_rate": min(failed_above) if failed_above else None,
        "censored": "all_pass" if len(ok) == len(rates) else "all_fail" if not ok else None,
        "non_monotonic": best is not None and any(not outcomes[r] for r in rates if r < best),
        "tested": rates,
    }


def fair_shares(
    traces: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    start: float,
    end: float,
) -> dict[str, Any]:
    work = {t: 0.0 for t in weights}
    for row in traces:
        if (
            row["kind"] == "lease"
            and row["tenant"] in work
            and row["executed_work"] is not None
            and start <= row["reserved_at"] < end
        ):
            work[row["tenant"]] += row["executed_work"]
    normalized = {t: work[t] / weights[t] for t in weights}
    mean = sum(normalized.values()) / len(normalized) if normalized else 0.0
    return {
        "work_per_weight": normalized,
        "max_deviation": max(abs(v - mean) for v in normalized.values()) / mean if mean else math.nan,
        "jain": jain(list(normalized.values())),
    }
