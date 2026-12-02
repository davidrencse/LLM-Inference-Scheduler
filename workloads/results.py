from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ClientResult:
    index: int
    tenant_id: str
    slo_class: str
    planned_at: float
    sent_at: float
    input_tokens: int
    output_cap: int
    first_at: float | None = None
    last_at: float | None = None
    end_at: float | None = None
    tokens: int = 0
    frames: int = 0
    count_verified: bool = True
    engine_tokens: int | None = None
    cached_tokens: int | None = None
    success: bool = False
    admitted: bool = False
    reason: str = "unresolved"
