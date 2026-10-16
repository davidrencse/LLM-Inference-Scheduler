from __future__ import annotations

from typing import Any

from .adaptive import JointFeasibility, WeightedScore
from .base import Candidate, Choice, RoutingContext, RoutingPolicy
from .baselines import Hybrid, LeastWork, LongestPrefix, RandomPolicy, RoundRobin, ShortestQueue

POLICIES: dict[str, type[RoutingPolicy]] = {
    p.name: p
    for p in (
        RandomPolicy,
        RoundRobin,
        ShortestQueue,
        LeastWork,
        LongestPrefix,
        Hybrid,
        WeightedScore,
        JointFeasibility,
    )
}


def make_policy(name: str, **params: Any) -> RoutingPolicy:
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}")
    return POLICIES[name](**params)


__all__ = ["POLICIES", "Candidate", "Choice", "RoutingContext", "RoutingPolicy", "make_policy"]
