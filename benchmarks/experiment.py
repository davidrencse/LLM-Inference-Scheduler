from __future__ import annotations

import itertools
import platform
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from typing import Any

from scheduler.admission.limits import TenantConfig
from scheduler.observability.trace import anonymize
from scheduler.policies import POLICIES, make_policy
from scheduler.prediction.length import (
    FrozenLengthPredictor,
)
from scheduler.prediction.profile import LatencyProfile
from sim.cluster import SIM_TRACE_SECRET, SimCluster, SimConfig
from workloads.generators import WorkloadSpec, generate

from .fitting import fit_from_traces
from .jobs import Job, run_all
from .metrics import (
    fair_shares,
    gain_ceiling,
    paired_interval,
    passes,
    relative_gain,
    sustainable_rate,
)
from .plan import Plan, Variant

ADAPTIVE = "joint_feasibility"


class Experiment:
    def __init__(self, plan: Plan, workers: int | None = None) -> None:
        self.plan, self.workers = plan, workers
        self.profile = LatencyProfile((0.0,) * 6, (0.0,) * 4, 1, "unfitted")
        self.lengths = FrozenLengthPredictor()
        self.report: dict[str, Any] = {}

    def _runs(
        self, variants: Mapping[str, Variant], workloads: Iterable[str], rates: Iterable[float], seeds: Any
    ) -> dict[tuple[str, str, float], list[dict[str, Any]]]:
        keys = list(itertools.product(variants, workloads, rates))
        jobs = [
            Job(self.plan, variants[v], w, rate, seed, self.profile, self.lengths)
            for v, w, rate in keys
            for seed in seeds
        ]
        results = [o.summary for o in run_all(jobs, self.workers)]
        n = len(tuple(seeds))
        return {k: results[i * n : (i + 1) * n] for i, k in enumerate(keys)}

    def train(self) -> None:
        plan = self.plan
        jobs = [
            Job(plan, Variant("hybrid"), w, rate, seed, self.profile, self.lengths, keep_traces=True)
            for w in plan.workloads
            for rate in plan.rates
            for seed in plan.train_seeds
        ]
        outcomes = run_all(jobs, self.workers)
        last = plan.train_seeds[-1]
        rows = [(job.seed == last, t) for job, o in zip(jobs, outcomes, strict=True) for t in o.traces]
        self.profile, self.lengths, censoring = fit_from_traces(
            [t for held, t in rows if not held],
            [t for held, t in rows if held],
            batch_knee=plan.engine.max_sequences,
            source="synthetic",
            config_id="",
        )
        self.report["training"] = {
            "holdout_errors": self.profile.holdout,
            "ttft_coef": self.profile.ttft_coef,
            "tpot_coef": self.profile.tpot_coef,
            "censoring": censoring,
        }

    def validate(self) -> dict[str, Variant]:
        plan = self.plan
        candidates = {name: Variant(name) for name in POLICIES if name not in ("hybrid", "weighted", ADAPTIVE)}
        candidates |= {f"hybrid[{d}]": Variant("hybrid", {"delta": d}) for d in plan.hybrid_deltas}
        candidates |= {f"weighted[{i}]": Variant("weighted", dict(w)) for i, w in enumerate(plan.weighted_grid)}
        runs = self._runs(candidates, plan.workloads, plan.rates, plan.validation_seeds)
        score = {
            name: sum(s["goodput"] for (v, _, _), rows in runs.items() if v == name for s in rows)
            for name in candidates
        }
        chosen = {
            v.policy: v
            for prefix in ("hybrid[", "weighted[")
            for v in [candidates[max((n for n in candidates if n.startswith(prefix)), key=score.__getitem__)]]
        }
        chosen |= {n: v for n, v in candidates.items() if "[" not in n}

        def label(v: Variant) -> str:
            return next(n for n, c in candidates.items() if c == v)

        strongest = {}
        for w, rate in itertools.product(plan.workloads, plan.rates):
            strongest[f"{w}@{rate}"] = max(
                chosen, key=lambda p: sum(s["goodput"] for s in runs[(label(chosen[p]), w, rate)])
            )
        self.report["validation"] = {
            "total_goodput": score,
            "frozen": {n: dict(v.params) for n, v in chosen.items()},
            "strongest_baseline": strongest,
        }
        return {**chosen, ADAPTIVE: Variant(ADAPTIVE)}

    def test(self, variants: Mapping[str, Variant]) -> None:
        plan = self.plan
        runs = self._runs(variants, plan.workloads, plan.rates, plan.test_seeds)
        fixed, capacity = [], {}
        for w in plan.workloads:
            for rate in plan.rates:
                fixed.append(self._compare(w, rate, {v: runs[(v, w, rate)] for v in variants}))
            capacity[w] = {
                v: sustainable_rate({r: passes(runs[(v, w, r)], plan.guardrails) for r in plan.rates})
                for v in variants
            }
        self.report["fixed_load"], self.report["capacity"] = fixed, capacity

    def _compare(self, workload: str, rate: float, rows: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
        def series(v: str, name: str = "goodput") -> list[float]:
            return [s[name] for s in rows[v]]

        def mean(values: Sequence[float]) -> float:
            return sum(values) / len(values)

        base = self.report["validation"]["strongest_baseline"][f"{workload}@{rate}"]
        attainment = mean(series(base, "attainment"))
        ceiling = gain_ceiling(attainment)
        gain = relative_gain(mean(series(base)), mean(series(ADAPTIVE)))
        stress = ceiling is None or ceiling >= self.plan.stress_headroom
        interval = paired_interval(series(base), series(ADAPTIVE))
        best = max((v for v in rows if v != ADAPTIVE), key=lambda v: mean(series(v)))
        if stress:
            target = None if gain is None else gain >= 0.10
        else:
            target = gain is not None and gain >= -0.05
        return {
            "workload": workload,
            "rate": rate,
            "strongest_baseline": base,
            "best_observed_baseline": best,
            "gain_over_best_observed": relative_gain(mean(series(best)), mean(series(ADAPTIVE))),
            "baseline_attainment": attainment,
            "gain_ceiling": ceiling,
            "stress_regime": stress,
            "relative_gain": gain,
            "absolute_gain": interval,
            "versus_hybrid": paired_interval(series("hybrid"), series(ADAPTIVE)),
            "versus_weighted": paired_interval(series("weighted"), series(ADAPTIVE)),
            "target_met": target,
            "policies": {
                v: {
                    "goodput": mean(series(v)),
                    "attainment": mean(series(v, "attainment")),
                    "rejection_rate": mean(series(v, "rejection_rate")),
                    "runs": rows[v],
                }
                for v in rows
            },
        }

    def ablate(self, variants: Mapping[str, Variant]) -> None:
        base, plan = variants[ADAPTIVE], self.plan
        ablations = {
            "adaptive": base,
            "engine_cache_off": replace(base, prefix_cache=False),
            "cache_signal_off": replace(base, prefix_signal=False),
            "online_lengths": replace(base, online=True),
            "pressure_0.25": replace(base, params={"pressure_weight": 0.25}),
            "uncertainty_0.25": replace(base, params={"uncertainty_weight": 0.25}),
            "admission_reject_infeasible": replace(base, core={"admission": "reject_infeasible"}),
        }
        runs = self._runs(ablations, plan.workloads, plan.ablation_rates, plan.test_seeds)
        self.report["ablations"] = {
            f"{w}@{rate}": {
                name: {
                    "goodput": sum(s["goodput"] for s in rows) / len(rows),
                    "attainment": sum(s["attainment"] for s in rows) / len(rows),
                    "versus_adaptive": paired_interval(
                        [s["goodput"] for s in runs[("adaptive", w, rate)]], [s["goodput"] for s in rows]
                    ),
                    "changes_shared_controls": name.startswith(("engine_", "admission_")),
                }
                for name in ablations
                for rows in [runs[(name, w, rate)]]
            }
            for w in plan.workloads
            for rate in plan.ablation_rates
        }

    def fairness(self, variants: Mapping[str, Variant]) -> None:
        weights = {"light": 1.0, "heavy": 3.0}
        mix = next(iter(self.plan.workloads.values())).classes
        spec = WorkloadSpec("fairness", mix, tenants=(("light", 0.5), ("heavy", 0.5)))
        settings = {
            "hybrid": variants["hybrid"],
            ADAPTIVE: variants[ADAPTIVE],
            f"{ADAPTIVE}, quantum 50": replace(variants[ADAPTIVE], core={"quantum": 50.0}),
            f"{ADAPTIVE}, quantum 5000": replace(variants[ADAPTIVE], core={"quantum": 5000.0}),
        }
        self.report["fairness"] = {name: self._shares(v, spec, weights) for name, v in settings.items()}

    def _shares(self, v: Variant, spec: WorkloadSpec, weights: Mapping[str, float]) -> dict[str, Any]:
        cluster = SimCluster(
            SimConfig(
                replicas=self.plan.replicas,
                engine=self.plan.engine,
                core={**self.plan.core, **v.core, "max_queued": 10**6, "max_queued_tokens": 10**9},
                drain=900.0,
            ),
            make_policy(v.policy, **v.params),
            {n: replace(s, deadline=900.0) for n, s in self.plan.slos.items()},
            [TenantConfig(t, weight=w, max_queued=10**6, max_queued_tokens=10**9) for t, w in weights.items()],
            profile=self.profile,
            lengths=self.lengths,
        )
        start, end = cluster.cfg.warm_start + 30.0, cluster.cfg.warm_start + 90.0
        backlog: list[int] = []

        def sample() -> None:
            backlog.append(min(len(q.items) for q in cluster.core.queue.tenants()))

        for i in range(int(2 * (end - start)) + 1):
            cluster.at(start + i / 2, sample)
        report = cluster.run(generate(spec, max(self.plan.rates) * 2, 90.0, self.plan.test_seeds[0]))
        names = {anonymize(SIM_TRACE_SECRET, t): t for t in weights}
        rows = [{**r, "tenant": names[r["tenant"]]} for r in report.traces if r["kind"] == "lease"]
        shares = fair_shares(rows, weights, start, end)
        return {**shares, "continuously_backlogged": min(backlog) > 0, "min_backlog": min(backlog)}

    def run(self) -> dict[str, Any]:
        self.train()
        variants = self.validate()
        self.test(variants)
        self.ablate(variants)
        self.fairness(variants)
        self.report["meta"] = {
            "evidence": "SYNTHETIC functional simulation; says nothing about real GPU performance",
            "python": sys.version,
            "platform": platform.platform(),
            "versions": {p: version(p) for p in ("inference-scheduler", "numpy", "pydantic", "httpx")},
            "plan": asdict(self.plan),
        }
        return self.report
