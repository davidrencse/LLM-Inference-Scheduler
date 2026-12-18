from __future__ import annotations

import json
import random

from scheduler.admission.limits import TenantConfig
from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.core.config import CoreConfig, ReplicaConfig
from scheduler.core.observer import DecisionInfo, Observer
from scheduler.core.scheduler import SchedulerCore
from scheduler.core.types import Dispatch, EngineEvent, EventKind, Request, SLOClass, StartDrain, Telemetry
from scheduler.policies import POLICIES, make_policy


class Timings(Observer):
    def __init__(self) -> None:
        self.seconds: list[float] = []

    def decision(self, info: DecisionInfo) -> None:
        self.seconds.append(info.seconds)


def measure(policy: str, replicas: int, decisions: int = 4000, per_replica: int = 24) -> dict[str, float]:
    timings = Timings()
    core = SchedulerCore(
        CoreConfig(model_config_id="m", max_outstanding=per_replica + 8),
        [TenantConfig("t", max_outstanding=10**6, max_queued=10**6)],
        [ReplicaConfig(f"r{i}", can_prove_drain=True) for i in range(replicas)],
        make_policy(policy),
        PrefixIndex(16),
        now=0.0,
        observer=timings,
    )
    for e in core.drain_effects():
        assert isinstance(e, StartDrain)
        core.on_recovery(e, True, 0.0)
    now = 1.0
    for _ in range(3):
        now += 0.1
        for r in core.workers:
            core.on_health(r, True, now)
            core.on_telemetry(Telemetry(r, now, "m", running=0, waiting=0), now)
    rng, live = random.Random(0), []
    keyer, scope = PrefixKeyer(b"overhead-benchmark", 16), KeyScope("g", "m", "t", "e")
    prefixes = [tuple(rng.randrange(30_000) for _ in range(1024)) for _ in range(16)]
    slo = SLOClass("c", 1.0, 0.05, 1e6)
    for i in range(decisions):
        tokens = rng.choice(prefixes) + tuple(rng.randrange(30_000) for _ in range(200))
        keys = keyer.keys(tokens, scope)
        core.submit(Request(f"q{i}", "t", now, now + 1e6, "m", tokens, 200, 100.0, keys, slo), now)
        core.pump(now)
        for e in core.drain_effects():
            if isinstance(e, Dispatch):
                core.handoff(e.lease, now)
                core.on_event(EngineEvent(EventKind.TOKENS, e.lease.key, e.lease.incarnation, tokens=1), now)
                live.append(e.lease)
        while len(live) > per_replica * replicas:
            lease = live.pop(rng.randrange(len(live)))
            core.on_event(EngineEvent(EventKind.TERMINAL, lease.key, lease.incarnation), now)
        core.drain_effects()
    ordered = sorted(timings.seconds[decisions // 4 :])
    return {f"p{q}_ms": round(1000 * ordered[int(q / 100 * (len(ordered) - 1))], 4) for q in (50, 99)}


if __name__ == "__main__":
    print(json.dumps({p: {n: measure(p, n) for n in (4, 32)} for p in sorted(POLICIES)}, indent=1))
