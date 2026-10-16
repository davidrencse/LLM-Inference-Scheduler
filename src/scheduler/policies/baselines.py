from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from scheduler.core.types import Request

from .base import Candidate, Choice, RoutingContext, RoutingPolicy, argmin


@dataclass(frozen=True)
class RandomPolicy(RoutingPolicy):
    name: ClassVar[str] = "random"

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        return Choice(random.Random(f"{ctx.seed}:{ctx.sequence}").choice(candidates))


@dataclass(frozen=True)
class RoundRobin(RoutingPolicy):
    name: ClassVar[str] = "round_robin"

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        return Choice(argmin(candidates, ctx, lambda c: ()))


@dataclass(frozen=True)
class ShortestQueue(RoutingPolicy):
    name: ClassVar[str] = "shortest_queue"

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        def depth(c: Candidate) -> tuple[float]:
            s = c.snapshot
            if s.active_count is None or s.waiting_count is None:
                return (s.outstanding,)
            return (s.active_count + s.waiting_count + s.dispatched_since_telemetry,)

        return Choice(argmin(candidates, ctx, depth))


@dataclass(frozen=True)
class LeastWork(RoutingPolicy):
    name: ClassVar[str] = "least_work"

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        return Choice(argmin(candidates, ctx, lambda c: (c.snapshot.outstanding_work,)))


@dataclass(frozen=True)
class LongestPrefix(RoutingPolicy):
    name: ClassVar[str] = "longest_prefix"

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        return Choice(argmin(candidates, ctx, lambda c: (-c.effective_hit, c.snapshot.outstanding_work)))


@dataclass(frozen=True)
class Hybrid(RoutingPolicy):
    name: ClassVar[str] = "hybrid"
    delta: float = 1.0
    work_ref: float = 2000.0

    def __post_init__(self) -> None:
        if self.delta < 0 or self.work_ref <= 0:
            raise ValueError("hybrid needs delta >= 0 and work_ref > 0")

    def select(self, request: Request, candidates: Sequence[Candidate], ctx: RoutingContext) -> Choice:
        limit = min(c.snapshot.outstanding_work for c in candidates) + self.delta * self.work_ref
        near = [c for c in candidates if c.snapshot.outstanding_work <= limit]
        return Choice(argmin(near, ctx, lambda c: (-c.effective_hit, c.snapshot.outstanding_work)))
