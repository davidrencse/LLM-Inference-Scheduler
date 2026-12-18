from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from scheduler.core.types import SLOClass
from sim.engine import EngineConfig
from workloads.generators import ClassMix, WorkloadSpec

from .metrics import (
    Guardrails,
)

ADAPTIVE = "joint_feasibility"


@dataclass(frozen=True)
class Variant:
    policy: str
    params: Mapping[str, Any] = field(default_factory=dict)
    core: Mapping[str, Any] = field(default_factory=dict)
    prefix_cache: bool = True
    prefix_signal: bool = True
    online: bool = False


@dataclass(frozen=True)
class Plan:
    slos: Mapping[str, SLOClass]
    workloads: Mapping[str, WorkloadSpec]
    engine: EngineConfig
    replicas: int
    core: Mapping[str, Any]
    warmup: float
    window: float
    rates: tuple[float, ...]
    train_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    guardrails: Guardrails
    hybrid_deltas: tuple[float, ...]
    weighted_grid: tuple[Mapping[str, float], ...]
    ablation_rates: tuple[float, ...]
    stress_headroom: float = 0.10

    def __post_init__(self) -> None:
        seeds = [*self.train_seeds, *self.validation_seeds, *self.test_seeds]
        if len(set(seeds)) != len(seeds):
            raise ValueError("train, validation and test seeds must be disjoint")


def load_plan(path: Path) -> Plan:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    workloads = {}
    for name, w in raw["workloads"].items():
        classes = tuple(ClassMix(**c) for c in w.pop("classes"))
        tenants = tuple((t, float(s)) for t, s in w.pop("tenants", {"t0": 1.0}).items())
        workloads[name] = WorkloadSpec(name=name, classes=classes, tenants=tenants, **w)
    return Plan(
        slos={n: SLOClass(n, s["ttft"], s["tpot"], s["deadline"]) for n, s in raw["slo_classes"].items()},
        workloads=workloads,
        engine=EngineConfig(**raw.get("engine", {})),
        replicas=raw["replicas"],
        core=raw.get("core", {}),
        warmup=raw["warmup"],
        window=raw["window"],
        rates=tuple(raw["rates"]),
        train_seeds=tuple(raw["seeds"]["train"]),
        validation_seeds=tuple(raw["seeds"]["validation"]),
        test_seeds=tuple(raw["seeds"]["test"]),
        guardrails=Guardrails(**raw["guardrails"]),
        hybrid_deltas=tuple(raw["tuning"]["hybrid_delta"]),
        weighted_grid=tuple(raw["tuning"]["weighted"]),
        ablation_rates=tuple(raw["ablation_rates"]),
        stress_headroom=raw.get("stress_headroom", 0.10),
    )
