from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TenantConfig:
    tenant_id: str
    weight: float = 1.0
    trust_group: str = "default"
    slo_class: str = "interactive"
    allowed_classes: tuple[str, ...] = ()
    max_queued: int = 256
    max_queued_tokens: int = 2_000_000
    max_outstanding: int = 256
    requests_per_second: float | None = None
    tokens_per_second: float | None = None
    burst_seconds: float = 10.0


@dataclass(frozen=True, slots=True)
class Rejection:
    http_status: int
    reason: str


class TokenBucket:
    def __init__(self, rate: float, burst: float, now: float) -> None:
        self.rate, self.burst = rate, burst
        self._level, self._at = burst, now

    def _refill(self, now: float) -> None:
        self._level = min(self.burst, self._level + max(0.0, now - self._at) * self.rate)
        self._at = now

    def has(self, amount: float, now: float) -> bool:
        self._refill(now)
        return self._level >= amount

    def take(self, amount: float) -> None:
        self._level -= amount


class TenantRate:
    def __init__(self, cfg: TenantConfig, now: float) -> None:
        def bucket(rate: float | None) -> TokenBucket | None:
            return None if rate is None else TokenBucket(rate, max(1.0, rate * cfg.burst_seconds), now)

        self._requests = bucket(cfg.requests_per_second)
        self._tokens = bucket(cfg.tokens_per_second)

    def admit(self, tokens: int, now: float) -> bool:
        if self._requests and not self._requests.has(1, now):
            return False
        if self._tokens and not self._tokens.has(tokens, now):
            return False
        if self._requests:
            self._requests.take(1)
        if self._tokens:
            self._tokens.take(tokens)
        return True
