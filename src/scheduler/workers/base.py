from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from scheduler.core.types import EngineEvent, Lease, Request, Telemetry


@dataclass(frozen=True, slots=True)
class Capabilities:
    confirm_cancel: bool
    prove_drain: bool
    restart: bool
    token_counts: bool
    cached_tokens: bool


@dataclass(frozen=True, slots=True)
class StreamItem:
    event: EngineEvent
    text: str = ""
    finish_reason: str | None = None
    count_verified: bool = True


@dataclass(frozen=True, slots=True)
class RecoveryProof:
    proven: bool
    boot_id: str | None = None


class WorkerAdapter(Protocol):
    replica_id: str
    capabilities: Capabilities

    def dispatch(self, request: Request, lease: Lease) -> AsyncIterator[StreamItem]: ...

    async def cancel(self, lease: Lease) -> bool: ...

    async def poll_metrics(self) -> Telemetry: ...

    async def check_health(self) -> bool: ...

    async def drain(self, new_incarnation: int, grace: float) -> RecoveryProof: ...

    async def restart(self, new_incarnation: int) -> RecoveryProof: ...

    async def aclose(self) -> None: ...


class WorkerController(Protocol):
    async def stop(self) -> bool: ...

    async def start(self) -> None: ...
