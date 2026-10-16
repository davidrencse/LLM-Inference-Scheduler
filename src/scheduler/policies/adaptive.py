from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from scheduler.core.types import Request

from .base import Candidate, Choice, RoutingContext, RoutingPolicy, argmin


@dataclass(frozen=True, slots=True)
class JointScore:
    feasible: bool
    latency: float
    violation: float


def joint_score(request: Request, c: Candidate, now: float, overhead: float) -> JointScore:
    assert c.timing is not None
    ttft = (now - request.arrival + c.timing.first_token) / request.slo.ttft_budget
    tpot = c.timing.tpot / request.slo.tpot_budget if request.output_cap > 1 else 0.0
    completion = c.timing.completion(request.predicted_output, overhead) / (request.deadline - now)
    violation = max(0.0, ttft - 1) + max(0.0, tpot - 1) + max(0.0, completion - 1)
    return JointScore(ttft <= 1 and tpot <= 1 and completion <= 1, ttft + tpot, violation)


@dataclass(frozen=True)
class JointFeasibility(RoutingPolicy):
    name: ClassVar[str] = "joint_feasibility"
    needs_timing: ClassVar[bool] = True
    overhead: float = 0.0
    pressure_weight: float = 0.0
    uncertainty_weight: float = 0.0

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        scores = {c.index: joint_score(request, c, ctx.now, self.overhead) for c in candidates}

        def risk(c: Candidate) -> float:
            return (
                scores[c.index].latency
                + self.pressure_weight * pressure(c)
                + self.uncertainty_weight * uncertainty(c)
            )

        feasible = [c for c in candidates if scores[c.index].feasible]
        if feasible:
            best = argmin(feasible, ctx, lambda c: (risk(c), c.snapshot.outstanding))
            return Choice(best, risk(best), True)
        best = argmin(candidates, ctx, lambda c: (scores[c.index].violation, risk(c), c.snapshot.outstanding))
        return Choice(best, scores[best.index].violation, False)


def pressure(c: Candidate) -> float:
    return c.snapshot.kv_utilization or 0.0


def uncertainty(c: Candidate) -> float:
    return 1.0 - c.hit_confidence if c.hit_tokens else 0.0


@dataclass(frozen=True)
class WeightedScore(RoutingPolicy):
    name: ClassVar[str] = "weighted"
    needs_timing: ClassVar[bool] = True
    a: float = 1.0
    b: float = 1.0
    c: float = 1.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def __post_init__(self) -> None:
        if min(self.a, self.b, self.c, self.d, self.e, self.f) < 0:
            raise ValueError("weights must be nonnegative")

    def score(self, request: Request, cand: Candidate, now: float) -> float:
        assert cand.timing is not None
        ttft = (now - request.arrival + cand.timing.first_token) / request.slo.ttft_budget
        total = self.a * ttft + self.c * max(0.0, ttft - 1)
        if request.output_cap > 1:
            tpot = cand.timing.tpot / request.slo.tpot_budget
            total += self.b * tpot + self.d * max(0.0, tpot - 1)
        return total + self.e * pressure(cand) + self.f * uncertainty(cand)

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        best = argmin(candidates, ctx, lambda c: (self.score(request, c, ctx.now), float(c.snapshot.outstanding)))
        return Choice(best, self.score(request, best, ctx.now))
