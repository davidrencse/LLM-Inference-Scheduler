from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Admission(StrEnum):
    DISPATCH = "dispatch"
    REJECT_INFEASIBLE = "reject_infeasible"


@dataclass(frozen=True, slots=True)
class CoreConfig:
    model_config_id: str
    context_limit: int = 4096
    max_queued: int = 1024
    max_queued_tokens: int = 8_000_000
    max_queued_bytes: int = 64_000_000
    max_outstanding: int = 32
    max_outstanding_work: float = 200_000.0
    quantum: float = 500.0
    max_reconcile: float = 4000.0
    debt_floor: float = 8000.0
    dispatch_batch: int = 16
    scan_budget: int = 2048
    max_attempts: int = 3
    telemetry_stale: float = 1.5
    health_stale: float = 3.0
    isolate_after: float = 10.0
    reentry_samples: int = 2
    mismatch_grace: float = 2.0
    mismatch_samples: int = 5
    cancel_budget: float = 5.0
    drain_grace: float = 10.0
    drain_budget: float = 30.0
    restart_budget: float = 300.0
    startup_budget: float = 600.0
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    cap_floor: int = 2
    cap_shrink: float = 0.75
    cap_cooldown: float = 5.0
    cap_grow_after: float = 30.0
    tombstone_ttl: float = 120.0
    max_tombstones: int = 20_000
    admission: Admission = Admission.DISPATCH
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "admission", Admission(self.admission))


@dataclass(frozen=True, slots=True)
class ReplicaConfig:
    replica_id: str
    can_confirm_cancel: bool = False
    can_prove_drain: bool = False
    can_restart: bool = False
