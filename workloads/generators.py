from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np

PrefixMode = Literal["none", "low", "shared", "hot", "skewed"]
Arrival = Literal["poisson", "bursty"]
VOCABULARY = 30_000


@dataclass(frozen=True)
class ClassMix:
    slo_class: str
    share: float
    input_median: float
    input_sigma: float
    output_median: float
    output_sigma: float
    output_cap: int
    input_max: int


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    classes: tuple[ClassMix, ...]
    arrival: Arrival = "poisson"
    prefix: PrefixMode = "none"
    prefix_groups: int = 16
    prefix_tokens: int = 1024
    zipf_exponent: float = 1.1
    burst_factor: float = 4.0
    burst_seconds: float = 2.0
    shift_at: float | None = None
    abandon_share: float = 0.0
    tenants: tuple[tuple[str, float], ...] = (("t0", 1.0),)

    def __post_init__(self) -> None:
        if not self.classes or min(c.share for c in self.classes) <= 0:
            raise ValueError("every class needs a positive share")
        if self.burst_factor <= 1:
            raise ValueError("burst_factor must exceed 1")


@dataclass(frozen=True, slots=True)
class TraceItem:
    index: int
    planned_at: float
    tenant_id: str
    slo_class: str
    tokens: tuple[int, ...]
    output_cap: int
    true_output: int
    prefix_group: int | None = None
    abandon_after: float | None = None


def _arrivals(spec: WorkloadSpec, rate: float, duration: float, rng: np.random.Generator) -> list[float]:
    times: list[float] = []
    t = 0.0
    if spec.arrival == "poisson":
        while (t := t + rng.exponential(1 / rate)) < duration:
            times.append(t)
        return times
    period = spec.burst_seconds * spec.burst_factor
    phase = rng.uniform(0, period)
    while (t := t + rng.exponential(1 / (rate * spec.burst_factor))) < duration:
        if (t + phase) % period < spec.burst_seconds:
            times.append(t)
    return times


def _lognormal(rng: np.random.Generator, median: float, sigma: float, high: int) -> int:
    return int(np.clip(round(median * np.exp(rng.normal(0, sigma))), 1, high))


def _group_weights(spec: WorkloadSpec) -> tuple[float, np.ndarray]:
    n = spec.prefix_groups
    if spec.prefix == "none":
        return 0.0, np.ones(1)
    if spec.prefix == "low":
        return 0.1, np.full(n, 1 / n)
    if spec.prefix == "shared":
        return 1.0, np.ones(1)
    if spec.prefix == "hot":
        if n == 1:
            return 0.8, np.ones(1)
        return 1.0, np.array([0.8, *([0.2 / (n - 1)] * (n - 1))])
    ranks = np.arange(1, n + 1, dtype=float) ** -spec.zipf_exponent
    return 1.0, ranks / ranks.sum()


def generate(spec: WorkloadSpec, rate: float, duration: float, seed: int) -> list[TraceItem]:
    if rate <= 0 or duration <= 0:
        raise ValueError("rate and duration must be positive")
    arrivals_seed, body_seed, prefix_seed = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(body_seed)
    prefix_rng = np.random.default_rng(prefix_seed)
    share, weights = _group_weights(spec)
    phases = 2 if spec.shift_at is not None else 1
    prefixes = prefix_rng.integers(1, VOCABULARY, (phases * len(weights), spec.prefix_tokens))
    class_p = np.array([c.share for c in spec.classes])
    tenant_p = np.array([w for _, w in spec.tenants])
    items = []
    for i, at in enumerate(_arrivals(spec, rate, duration, np.random.default_rng(arrivals_seed))):
        c = spec.classes[rng.choice(len(spec.classes), p=class_p / class_p.sum())]
        tenant = spec.tenants[rng.choice(len(spec.tenants), p=tenant_p / tenant_p.sum())][0]
        body = rng.integers(1, VOCABULARY, _lognormal(rng, c.input_median, c.input_sigma, c.input_max)).tolist()
        group = None
        if rng.random() < share:
            group = int(rng.choice(len(weights), p=weights))
            if spec.shift_at is not None and at >= spec.shift_at:
                group += len(weights)
            body = prefixes[group].tolist() + body
        output = _lognormal(rng, c.output_median, c.output_sigma, 1_000_000)
        abandon = float(rng.exponential(2.0)) if rng.random() < spec.abandon_share else None
        items.append(TraceItem(i, at, tenant, c.slo_class, tuple(body), c.output_cap, output, group, abandon))
    return items


def to_text(tokens: Sequence[int]) -> str:
    return " ".join(f"w{t}" for t in tokens)


def save_trace(items: Sequence[TraceItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item)) + "\n")


def load_trace(path: Path) -> list[TraceItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        items.append(TraceItem(**{**raw, "tokens": tuple(raw["tokens"])}))
    if any(b.planned_at < a.planned_at for a, b in pairwise(items)):
        raise ValueError("trace arrivals must be sorted")
    return items
