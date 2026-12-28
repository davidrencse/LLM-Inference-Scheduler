from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import ClassVar, NamedTuple

from scheduler.core.types import Request

from .base import Candidate, Choice, RoutingContext, RoutingPolicy, argmin, rotation


class JointScore(NamedTuple):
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
        def rank(c: Candidate) -> tuple[bool, float, float, int]:
            score = joint_score(request, c, ctx.now, self.overhead)
            risk = score.latency + self.pressure_weight * pressure(c) + self.uncertainty_weight * uncertainty(c)
            # Feasible replicas sort first and compete on risk; the rest on violation, then risk.
            return not score.feasible, 0.0 if score.feasible else score.violation, risk, c.snapshot.outstanding

        ranked = [(rank(c), rotation(c, ctx), c) for c in candidates]
        (infeasible, violation, risk, _), _, best = min(ranked, key=itemgetter(0, 1))
        return Choice(best, violation if infeasible else risk, not infeasible)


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
