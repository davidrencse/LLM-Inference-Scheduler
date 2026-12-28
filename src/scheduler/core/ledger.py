from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass

from .types import Lease, LeaseKey, LeaseStatus, Outcome, Request


@dataclass(slots=True)
class LeaseRecord:
    lease: Lease
    request: Request
    prefill_estimate: float
    status: LeaseStatus = LeaseStatus.RESERVED
    acknowledged: bool = False
    generated: int = 0
    handoff_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    cancel_deadline: float | None = None
    client_outcome: Outcome | None = None
    predicted_hit: int = 0
    hit_age: float = 0.0

    @property
    def remaining_prefill(self) -> float:
        return 0.0 if self.generated else self.prefill_estimate

    @property
    def remaining_decode(self) -> float:
        return max(1.0, self.request.predicted_output - self.generated)

    @property
    def footprint_tokens(self) -> int:
        return self.request.input_count + self.request.output_cap


@dataclass(slots=True)
class ReplicaLoad:
    """Running totals over a replica's live leases; `version` changes whenever they do."""

    version: int = 0
    count: int = 0
    prefill: float = 0.0
    decode: float = 0.0
    footprint: int = 0


class Ledger:
    def __init__(self, tombstone_ttl: float, max_tombstones: int) -> None:
        self._ttl = tombstone_ttl
        self._max_tombstones = max_tombstones
        self._live: dict[LeaseKey, LeaseRecord] = {}
        self._by_replica: dict[str, dict[LeaseKey, LeaseRecord]] = {}
        self._by_tenant: dict[str, int] = {}
        self._loads: dict[str, ReplicaLoad] = {}
        self._tombstones: OrderedDict[LeaseKey, tuple[float, int, str]] = OrderedDict()
        self.released_total = 0
        self.reserved_total = 0

    def __len__(self) -> int:
        return len(self._live)

    def reserve(self, rec: LeaseRecord) -> None:
        key = rec.lease.key
        if key in self._live or key in self._tombstones:
            raise RuntimeError(f"duplicate lease {key}")
        self._live[key] = rec
        self._by_replica.setdefault(rec.lease.replica_id, {})[key] = rec
        tenant = rec.request.tenant_id
        self._by_tenant[tenant] = self._by_tenant.get(tenant, 0) + 1
        self.reserved_total += 1
        load = self.load(rec.lease.replica_id)
        load.version += 1
        load.count += 1
        load.prefill += rec.remaining_prefill
        load.decode += rec.remaining_decode
        load.footprint += rec.footprint_tokens

    def progress(self, rec: LeaseRecord, tokens: int) -> None:
        load = self._loads[rec.lease.replica_id]
        load.version += 1
        if rec.generated == 0:
            load.prefill -= rec.prefill_estimate
        before = rec.request.predicted_output - rec.generated
        after = before - tokens
        rec.generated += tokens
        load.decode += (after if after > 1.0 else 1.0) - (before if before > 1.0 else 1.0)

    def get(self, key: LeaseKey, incarnation: int | None = None) -> LeaseRecord | None:
        rec = self._live.get(key)
        if rec is None or (incarnation is not None and rec.lease.incarnation != incarnation):
            return None
        return rec

    def release(self, key: LeaseKey, incarnation: int, now: float, why: str) -> LeaseRecord | None:
        rec = self.get(key, incarnation)
        if rec is None:
            return None
        del self._live[key]
        del self._by_replica[rec.lease.replica_id][key]
        tenant = rec.request.tenant_id
        left = self._by_tenant[tenant] - 1
        if left:
            self._by_tenant[tenant] = left
        else:
            del self._by_tenant[tenant]
        self._tombstones[key] = (now + self._ttl, incarnation, why)
        while len(self._tombstones) > self._max_tombstones:
            self._tombstones.popitem(last=False)
        self.released_total += 1
        load = self.load(rec.lease.replica_id)
        load.version += 1
        load.count -= 1
        load.footprint -= rec.footprint_tokens
        if load.count:
            load.prefill -= rec.remaining_prefill
            load.decode -= rec.remaining_decode
        else:
            load.prefill = load.decode = 0.0  # drop any rounding error from fractional estimates
        return rec

    def expire_tombstones(self, now: float) -> None:
        while self._tombstones:
            key = next(iter(self._tombstones))
            if self._tombstones[key][0] > now:
                return
            del self._tombstones[key]

    def tombstone(self, key: LeaseKey) -> str | None:
        entry = self._tombstones.get(key)
        return entry[2] if entry else None

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstones)

    def on_replica(self, replica_id: str) -> Iterable[LeaseRecord]:
        return tuple(self._by_replica.get(replica_id, {}).values())

    def count(self, replica_id: str) -> int:
        return len(self._by_replica.get(replica_id, ()))

    def tenant_count(self, tenant_id: str) -> int:
        return self._by_tenant.get(tenant_id, 0)

    def started_since(self, replica_id: str, at: float) -> int:
        n = 0
        for rec in reversed(self._by_replica.get(replica_id, {}).values()):  # newest first
            if rec.lease.started_at < at:
                break
            n += 1
        return n

    def load(self, replica_id: str) -> ReplicaLoad:
        load = self._loads.get(replica_id)
        if load is None:
            load = self._loads[replica_id] = ReplicaLoad()
        return load
