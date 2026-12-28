from __future__ import annotations

import math
from collections import OrderedDict
from typing import NamedTuple

from .keys import max_reusable_tokens
from .residency import ResidencyTracker

_AGE_EDGES = (5.0, 30.0, 120.0)
EXACT_AGE = -1.0
EXACT_PRIOR = 0.99


class PrefixHint(NamedTuple):
    tokens: int
    confidence: float
    age: float
    calibrated: bool


NO_HINT = PrefixHint(0, 0.0, 0.0, False)


class PrefixIndex:
    def __init__(
        self,
        block_size: int,
        *,
        ttl: float = 300.0,
        max_blocks: int = 50_000,
        prior: float = 0.9,
        decay: float = 120.0,
        min_evidence: int = 20,
        enabled: bool = True,
        residency: ResidencyTracker | None = None,
    ) -> None:
        self.residency = residency
        self.block_size = block_size
        self.enabled = enabled
        self._ttl, self._max_blocks = ttl, max_blocks
        self._prior, self._decay, self._min_evidence = prior, decay, min_evidence
        self._blocks: dict[str, OrderedDict[bytes, float]] = {}
        self._evidence: dict[tuple[str, int], tuple[int, int]] = {}

    def size(self, replica_id: str) -> int:
        return len(self._blocks.get(replica_id, ()))

    def learn(self, replica_id: str, keys: tuple[bytes, ...], now: float) -> None:
        if not self.enabled:
            return
        blocks = self._blocks.setdefault(replica_id, OrderedDict())
        for key in reversed(keys):
            blocks[key] = now
            blocks.move_to_end(key)
        while len(blocks) > self._max_blocks:
            blocks.popitem(last=False)
        while blocks and now - next(iter(blocks.values())) > self._ttl:
            blocks.popitem(last=False)

    def reset(self, replica_id: str) -> None:
        if self.residency is not None:
            self.residency.forget(replica_id)
        self._blocks.pop(replica_id, None)
        for k in [k for k in self._evidence if k[0] == replica_id]:
            del self._evidence[k]

    def lookup(self, replica_id: str, keys: tuple[bytes, ...], prompt_len: int, now: float) -> PrefixHint:
        if not self.enabled or not keys:
            return NO_HINT
        if self.residency is not None and self.residency.known(replica_id):
            return self._exact(self.residency.matched_blocks(replica_id, keys), replica_id, prompt_len)
        blocks = self._blocks.get(replica_id)
        # Keys are chained and learned together, first block last, so a replica that lacks the
        # first block cannot hold a later one.
        if not blocks or keys[0] not in blocks:
            return NO_HINT
        lo, hi = 0, len(keys)
        while lo < hi:
            mid = (lo + hi) // 2
            seen = blocks.get(keys[mid])
            if seen is not None and now - seen <= self._ttl:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return NO_HINT
        tokens = min(lo * self.block_size, max_reusable_tokens(prompt_len, self.block_size))
        if tokens == 0:
            return NO_HINT
        age = max(0.0, now - blocks[keys[lo - 1]])
        hits, n = self._evidence.get((replica_id, self._bucket(age)), (0, 0))
        if n >= self._min_evidence:
            return PrefixHint(tokens, (hits + 1) / (n + 2), age, True)
        return PrefixHint(tokens, self._prior * math.exp(-age / self._decay), age, False)

    def _exact(self, matched: int, replica_id: str, prompt_len: int) -> PrefixHint:
        tokens = min(matched * self.block_size, max_reusable_tokens(prompt_len, self.block_size))
        if tokens == 0:
            return NO_HINT
        hits, n = self._evidence.get((replica_id, self._bucket(EXACT_AGE)), (0, 0))
        if n >= self._min_evidence:
            return PrefixHint(tokens, (hits + 1) / (n + 2), EXACT_AGE, True)
        return PrefixHint(tokens, EXACT_PRIOR, EXACT_AGE, False)

    def observe(self, replica_id: str, hinted: int, age: float, cached: int) -> None:
        if hinted <= 0:
            return
        k = (replica_id, self._bucket(age))
        hits, n = self._evidence.get(k, (0, 0))
        if n >= 1000:
            hits, n = hits // 2, n // 2
        self._evidence[k] = (hits + (cached >= hinted), n + 1)

    @staticmethod
    def _bucket(age: float) -> int:
        return -1 if age < 0 else sum(age > e for e in _AGE_EDGES)
