from __future__ import annotations

from dataclasses import dataclass

from scheduler.policies.base import Choice

from .ledger import LeaseRecord
from .types import (
    ClientTerminal,
    EngineEvent,
    Lease,
    Outcome,
    Request,
    WorkerState,
)


@dataclass(frozen=True, slots=True)
class DecisionInfo:
    lease: Lease
    request: Request
    choice: Choice
    candidates: int
    seconds: float


@dataclass(frozen=True, slots=True)
class LeaseClosed:
    record: LeaseRecord
    why: str
    outcome: Outcome | None
    executed_work: float | None
    evidence_complete: bool
    cached_tokens: int | None
    at: float


class Observer:
    def decision(self, info: DecisionInfo) -> None: ...
    def lease_closed(self, info: LeaseClosed) -> None: ...
    def client_terminal(self, request: Request, effect: ClientTerminal, now: float) -> None: ...
    def worker_state(self, replica_id: str, old: WorkerState, new: WorkerState, reason: str) -> None: ...
    def late_event(self, event: EngineEvent) -> None: ...
