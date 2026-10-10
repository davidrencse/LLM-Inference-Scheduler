from __future__ import annotations

import json
import math
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from scheduler.core.types import Outcome

SERVED = frozenset({Outcome.NATURAL, Outcome.OUTPUT_CAP})


@dataclass(frozen=True, slots=True)
class LengthObservation:
    slo_class: str
    input_count: int
    output_cap: int
    generated: int
    outcome: Outcome
    elapsed: float = 0.0


def bucket(slo_class: str, input_count: int) -> str:
    return f"{slo_class}:{max(input_count, 1).bit_length()}"


def _quantile(values: Iterable[int], q: float) -> float:
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))])


class LengthPredictor(Protocol):
    def predict(self, slo_class: str, input_count: int, output_cap: int) -> float: ...

    def observe(self, obs: LengthObservation) -> None: ...


@dataclass
class FrozenLengthPredictor:
    table: dict[str, float] = field(default_factory=dict)
    cold_start: float = 256.0

    def predict(self, slo_class: str, input_count: int, output_cap: int) -> float:
        est = self.table.get(bucket(slo_class, input_count), self.table.get(slo_class, self.cold_start))
        return float(min(max(1.0, est), output_cap))

    def observe(self, obs: LengthObservation) -> None:
        pass

    @classmethod
    def fit(
        cls, data: Iterable[LengthObservation], *, q: float = 0.5, min_count: int = 20, cold: float = 256.0
    ) -> FrozenLengthPredictor:
        groups: dict[str, list[int]] = {}
        for o in data:
            if o.outcome in SERVED and o.generated > 0:
                groups.setdefault(bucket(o.slo_class, o.input_count), []).append(o.generated)
                groups.setdefault(o.slo_class, []).append(o.generated)
        return cls({k: _quantile(v, q) for k, v in groups.items() if len(v) >= min_count}, cold)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"cold_start": self.cold_start, "table": self.table}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> FrozenLengthPredictor:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(dict(raw["table"]), float(raw["cold_start"]))


class OnlineLengthPredictor:
    def __init__(
        self, base: FrozenLengthPredictor, *, q: float = 0.5, window: int = 200, min_count: int = 20
    ) -> None:
        self._base, self._q, self._window, self._min = base, q, window, min_count
        self._seen: dict[str, deque[int]] = {}

    def observe(self, obs: LengthObservation) -> None:
        if obs.outcome in SERVED and obs.generated > 0:
            key = bucket(obs.slo_class, obs.input_count)
            self._seen.setdefault(key, deque(maxlen=self._window)).append(obs.generated)

    def predict(self, slo_class: str, input_count: int, output_cap: int) -> float:
        seen = self._seen.get(bucket(slo_class, input_count))
        if seen is None or len(seen) < self._min:
            return self._base.predict(slo_class, input_count, output_cap)
        return float(min(max(1.0, _quantile(seen, self._q)), output_cap))


def censoring_report(data: Iterable[tuple[LengthObservation, float]]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[tuple[LengthObservation, float]]] = {}
    for obs, predicted in data:
        groups.setdefault(bucket(obs.slo_class, obs.input_count), []).append((obs, predicted))
    report = {}
    for key, rows in sorted(groups.items()):
        mix = Counter(o.outcome for o, _ in rows)
        served = [(o.generated, p) for o, p in rows if o.outcome in SERVED]
        report[key] = {
            "n": float(len(rows)),
            "served_fraction": len(served) / len(rows),
            **{str(outcome): float(mix[outcome]) for outcome in Outcome},
            "bias_on_served": sum(p - g for g, p in served) / len(served) if served else math.nan,
        }
    return report
