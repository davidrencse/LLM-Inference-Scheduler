from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from scheduler.core.types import Request

_EPS = 1e-9


@dataclass(slots=True)
class QueuedItem:
    request: Request
    charge: float
    enqueued_at: float


@dataclass(slots=True)
class TenantQueue:
    tenant_id: str
    quantum: float
    items: OrderedDict[str, QueuedItem] = field(default_factory=OrderedDict)
    deficit: float = 0.0
    tokens: int = 0
    size_bytes: int = 0

    @property
    def head(self) -> QueuedItem:
        return next(iter(self.items.values()))


class DeficitRoundRobin:
    def __init__(
        self, weights: dict[str, float], base_quantum: float, deficit_cap: float, debt_floor: float
    ) -> None:
        if base_quantum <= 0 or deficit_cap <= 0 or debt_floor < 0:
            raise ValueError("quantum and cap must be positive, debt floor nonnegative")
        if any(w <= 0 for w in weights.values()):
            raise ValueError("tenant weights must be positive")
        self.deficit_cap = deficit_cap
        self.debt_floor = debt_floor
        self._tenants = {t: TenantQueue(t, base_quantum * w) for t, w in weights.items()}
        self._ring: list[str] = []
        self._cursor = 0
        self.scans = 0
        self.count = 0
        self.size_bytes = 0

    def tenant(self, tenant_id: str) -> TenantQueue:
        return self._tenants[tenant_id]

    def tenants(self) -> Iterable[TenantQueue]:
        return self._tenants.values()

    def heads(self) -> Iterable[QueuedItem]:
        return (self._tenants[t].head for t in self._ring)

    def enqueue(self, item: QueuedItem, *, front: bool = False) -> None:
        if item.charge > self.deficit_cap:
            raise ValueError("charge exceeds the deficit cap; it could never be dispatched")
        q = self._tenants[item.request.tenant_id]
        if not q.items:
            self._ring.append(q.tenant_id)
        q.items[item.request.request_id] = item
        if front:
            q.items.move_to_end(item.request.request_id, last=False)
        q.tokens += item.request.input_count + item.request.output_cap
        q.size_bytes += item.request.size_bytes
        self.size_bytes += item.request.size_bytes
        self.count += 1

    def remove(self, tenant_id: str, request_id: str) -> QueuedItem | None:
        q = self._tenants[tenant_id]
        item = q.items.pop(request_id, None)
        if item is None:
            return None
        q.tokens -= item.request.input_count + item.request.output_cap
        q.size_bytes -= item.request.size_bytes
        self.size_bytes -= item.request.size_bytes
        self.count -= 1
        if not q.items:
            i = self._ring.index(tenant_id)
            del self._ring[i]
            if i < self._cursor:
                self._cursor -= 1
            if self._cursor >= len(self._ring):
                self._cursor = 0
            q.deficit = min(q.deficit, 0.0)
        return item

    def select(self, fits: Callable[[QueuedItem], bool]) -> QueuedItem | None:
        n = len(self._ring)
        fit_cache: dict[str, bool] = {}
        for _ in range(3):
            rounds = math.inf
            for _ in range(n):
                q = self._tenants[self._ring[self._cursor]]
                self.scans += 1
                item = q.head
                if q.tenant_id not in fit_cache:
                    fit_cache[q.tenant_id] = fits(item)
                if fit_cache[q.tenant_id]:
                    short = item.charge - q.deficit
                    if short <= _EPS * max(1.0, item.charge):
                        return item
                    rounds = min(rounds, max(1, math.ceil(short / q.quantum - _EPS)))
                self._cursor = (self._cursor + 1) % n
            if rounds == math.inf:
                return None
            for t in self._ring:
                q = self._tenants[t]
                q.deficit = min(self.deficit_cap, q.deficit + rounds * q.quantum)
        raise AssertionError("DRR made no progress although a head fits")

    def charge(self, item: QueuedItem) -> None:
        q = self._tenants[item.request.tenant_id]
        q.deficit = max(-self.debt_floor, q.deficit - item.charge)
        if self.remove(q.tenant_id, item.request.request_id) is None:
            raise RuntimeError("charged item was not queued")

    def adjust(self, tenant_id: str, credit: float) -> None:
        q = self._tenants[tenant_id]
        q.deficit = min(self.deficit_cap, max(-self.debt_floor, q.deficit + credit))
        if not q.items:
            q.deficit = min(q.deficit, 0.0)
