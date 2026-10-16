from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, TypeVar

from scheduler.core.types import ReplicaSnapshot, Request
from scheduler.prediction.cost import TimingPrediction


@dataclass(frozen=True, slots=True)
class Candidate:
    snapshot: ReplicaSnapshot
    index: int
    hit_tokens: int = 0
    hit_confidence: float = 0.0
    timing: TimingPrediction | None = None

    @property
    def effective_hit(self) -> float:
        return self.hit_tokens * self.hit_confidence


@dataclass(frozen=True, slots=True)
class RoutingContext:
    now: float
    sequence: int
    replica_count: int
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Choice:
    candidate: Candidate
    score: float = 0.0
    predicted_feasible: bool | None = None


class RoutingPolicy:
    name: ClassVar[str]
    needs_timing: ClassVar[bool] = False

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        raise NotImplementedError


T = TypeVar("T", bound=tuple[float, ...])


def rotation(c: Candidate, ctx: RoutingContext) -> int:
    return (c.index - ctx.sequence) % ctx.replica_count


def argmin(candidates: Sequence[Candidate], ctx: RoutingContext, key: Callable[[Candidate], T]) -> Candidate:
    return min(candidates, key=lambda c: (key(c), rotation(c, ctx)))
