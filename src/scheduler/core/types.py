from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, NamedTuple


class RequestState(StrEnum):
    RECEIVED = "received"
    VALIDATED = "validated"
    QUEUED = "queued"
    RESERVED = "reserved"
    DISPATCHING = "dispatching"
    RUNNING = "running"
    STREAMING = "streaming"
    COMPLETED = "completed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    FAILED = "failed"


class LeaseStatus(StrEnum):
    RESERVED = "reserved"
    HANDED_OFF = "handed_off"
    ACTIVE = "active"
    CANCEL_REQUESTED = "cancel_requested"
    UNCERTAIN = "uncertain"


class WorkerState(StrEnum):
    READY = "ready"
    SUSPECT = "suspect"
    ISOLATED = "isolated"
    DRAINING = "draining"
    RESTARTING = "restarting"
    OFFLINE = "offline"


class EventKind(StrEnum):
    STARTED = "started"
    TOKENS = "tokens"
    TERMINAL = "terminal"
    FAILED = "failed"
    UNSENT = "unsent"
    AMBIGUOUS = "ambiguous"
    CANCEL_ACK = "cancel_ack"


class Outcome(StrEnum):
    NATURAL = "natural"
    OUTPUT_CAP = "output_cap"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    FAILURE = "failure"


@dataclass(frozen=True, slots=True)
class SLOClass:
    name: str
    ttft_budget: float
    tpot_budget: float
    deadline: float

    def __post_init__(self) -> None:
        if min(self.ttft_budget, self.tpot_budget, self.deadline) <= 0:
            raise ValueError(f"SLO class {self.name}: all budgets must be positive")


class LeaseKey(NamedTuple):
    request_id: str
    attempt: int


@dataclass(frozen=True, slots=True)
class Request:
    request_id: str
    tenant_id: str
    arrival: float
    deadline: float
    model_config_id: str
    tokens: tuple[int, ...] = field(repr=False)
    output_cap: int
    predicted_output: float
    prefix_keys: tuple[bytes, ...] = field(repr=False)
    slo: SLOClass
    trust_group: str = "default"
    sampling: Mapping[str, Any] = field(default_factory=dict, repr=False)
    size_bytes: int = 0
    attempt: int = 1

    @property
    def input_count(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True, slots=True)
class Lease:
    key: LeaseKey
    replica_id: str
    incarnation: int
    reserved_work: float
    started_at: float
    deadline: float


@dataclass(frozen=True, slots=True)
class Telemetry:
    replica_id: str
    received_at: float
    model_config_id: str
    running: int | None = None
    waiting: int | None = None
    kv_utilization: float | None = None
    kv_capacity_tokens: int | None = None
    preemptions_total: float | None = None
    prefix_queries_total: float | None = None
    prefix_hits_total: float | None = None
    boot_id: str | None = None


class ReplicaSnapshot(NamedTuple):
    replica_id: str
    incarnation: int
    received_at: float
    health: WorkerState
    model_config_id: str
    outstanding: int
    outstanding_work: float
    outstanding_prefill: float
    outstanding_decode: float
    dispatched_since_telemetry: int
    active_count: int | None
    waiting_count: int | None
    kv_utilization: float | None
    outstanding_cap: int


# Built on every token and every decision: a named tuple is as immutable as a frozen
# dataclass and several times cheaper to construct.
class EngineEvent(NamedTuple):
    kind: EventKind
    key: LeaseKey
    incarnation: int
    tokens: int = 0
    outcome: Outcome | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Dispatch:
    lease: Lease
    request: Request


@dataclass(frozen=True, slots=True)
class CancelLease:
    lease: Lease


@dataclass(frozen=True, slots=True)
class ClientTerminal:
    request_id: str
    state: RequestState
    reason: str
    http_status: int
    outcome: Outcome | None = None
    event: EngineEvent | None = None


@dataclass(frozen=True, slots=True)
class StartDrain:
    replica_id: str
    old_incarnation: int
    new_incarnation: int
    grace: float


@dataclass(frozen=True, slots=True)
class StartRestart:
    replica_id: str
    old_incarnation: int
    new_incarnation: int


Effect = Dispatch | CancelLease | ClientTerminal | StartDrain | StartRestart
