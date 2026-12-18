from __future__ import annotations

import os
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from scheduler.admission.limits import TenantConfig
from scheduler.policies import make_policy
from scheduler.prediction.length import (
    FrozenLengthPredictor,
    LengthPredictor,
    OnlineLengthPredictor,
)
from scheduler.prediction.profile import LatencyProfile
from sim.cluster import SimCluster, SimConfig, SimReport
from workloads.generators import generate

from .metrics import (
    Window,
    summarize,
)
from .plan import Plan, Variant

ADAPTIVE = "joint_feasibility"


@dataclass(frozen=True)
class Job:
    plan: Plan
    variant: Variant
    workload: str
    rate: float
    seed: int
    profile: LatencyProfile
    lengths: FrozenLengthPredictor
    keep_traces: bool = False


@dataclass(frozen=True)
class JobResult:
    summary: dict[str, Any]
    traces: list[dict[str, Any]]


def simulate(job: Job) -> SimReport:
    plan, v = job.plan, job.variant
    spec = plan.workloads[job.workload]
    trace = generate(spec, job.rate, plan.warmup + plan.window, job.seed)
    lengths: LengthPredictor = OnlineLengthPredictor(job.lengths) if v.online else job.lengths
    cluster = SimCluster(
        SimConfig(
            replicas=plan.replicas,
            engine=replace(plan.engine, prefix_cache=v.prefix_cache),
            core={**plan.core, **v.core},
            prefix_signal=v.prefix_signal,
            drain=max(s.deadline for s in plan.slos.values()) + 10.0,
        ),
        make_policy(v.policy, **v.params),
        plan.slos,
        [TenantConfig(t, max_queued=10_000, max_outstanding=10_000) for t, _ in spec.tenants],
        profile=job.profile,
        lengths=lengths,
        seed=job.seed,
    )
    return cluster.run(trace)


def run_job(job: Job) -> JobResult:
    report = simulate(job)
    window = Window(SimConfig().warm_start + job.plan.warmup, job.plan.window)
    summary = summarize(report.results, job.plan.slos, window)
    leases = [t for t in report.traces if t["kind"] == "lease"]
    decisions = sorted(t["decision_seconds"] for t in leases)
    summary["decision_p99"] = decisions[int(0.99 * (len(decisions) - 1))] if decisions else None
    summary["preemptions"] = sum(e.preemptions for e in report.engines)
    summary["unreleased_leases"] = len(report.core.ledger)
    return JobResult(summary, leases if job.keep_traces else [])


def run_all(jobs: Sequence[Job], workers: int | None = None) -> list[JobResult]:
    order = list(range(len(jobs)))
    random.Random(0).shuffle(order)
    count = workers or max(1, (os.cpu_count() or 2) - 2)
    out: list[JobResult | None] = [None] * len(jobs)
    if count == 1 or len(jobs) == 1:
        for i in order:
            out[i] = run_job(jobs[i])
    else:
        with ProcessPoolExecutor(min(count, len(jobs))) as pool:
            for i, result in zip(order, pool.map(run_job, [jobs[i] for i in order]), strict=True):
                out[i] = result
    return [o for o in out if o is not None]
