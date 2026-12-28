from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import NamedTuple

from scheduler.cache.keys import max_reusable_tokens
from scheduler.core.types import Lease, Request


@dataclass(frozen=True, slots=True)
class EngineConfig:
    max_sequences: int = 32
    step_tokens: int = 1024
    kv_tokens: int = 60_000
    cache_blocks: int = 3_000
    block_size: int = 16
    step_base: float = 0.008
    per_prefill_token: float = 0.00018
    per_sequence: float = 0.0008
    prefix_cache: bool = True


@dataclass(slots=True)
class Sequence:
    lease: Lease
    request: Request
    target: int
    cached: int = 0
    prefilled: int = 0
    generated: int = 0
    started: bool = False

    @property
    def context(self) -> int:
        return self.request.input_count + self.generated


class Emission(NamedTuple):
    sequence: Sequence
    tokens: int
    finished: bool


class SimEngine:
    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.preemptions = 0
        self.hit_tokens = 0
        self.query_tokens = 0
        self._cache: OrderedDict[bytes, None] = OrderedDict()
        self._batch: list[tuple[Sequence, int]] = []

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def abort(self, lease: Lease) -> Sequence | None:
        for seq in (*self.running, *self.waiting):
            if seq.lease.key == lease.key:
                self._drop(seq)
                return seq
        return None

    def _drop(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        else:
            self.waiting.remove(seq)

    @property
    def busy(self) -> bool:
        return bool(self.running or self.waiting)

    @property
    def kv_used(self) -> int:
        return sum(s.prefilled + s.generated for s in self.running)

    def _lookup(self, request: Request) -> int:
        if not self.cfg.prefix_cache:
            return 0
        blocks = 0
        for key in request.prefix_keys:
            if key not in self._cache:
                break
            blocks += 1
        reusable = max_reusable_tokens(request.input_count, self.cfg.block_size)
        return min(blocks * self.cfg.block_size, reusable)

    def _store(self, request: Request) -> None:
        for key in reversed(request.prefix_keys):
            self._cache[key] = None
            self._cache.move_to_end(key)
        while len(self._cache) > self.cfg.cache_blocks:
            self._cache.popitem(last=False)

    def begin_step(self) -> float | None:
        cfg = self.cfg
        while len(self.running) > 1 and self.kv_used + len(self.running) > cfg.kv_tokens:
            victim = self.running.pop()
            victim.prefilled = 0
            self.waiting.appendleft(victim)
            self.preemptions += 1
        self._batch = []
        budget = cfg.step_tokens
        for seq in self.running:
            left = seq.context - seq.prefilled if seq.prefilled < seq.request.input_count else 0
            if left == 0:
                self._batch.append((seq, 0))
                budget -= 1
        for seq in self.running:
            if seq.prefilled < seq.request.input_count and budget > 0:
                budget -= self._prefill(seq, budget)
        while self.waiting and len(self.running) < cfg.max_sequences and budget > 0:
            seq = self.waiting[0]
            if self.running and self.kv_used + seq.context > cfg.kv_tokens:
                break
            self.waiting.popleft()
            hit = self._lookup(seq.request)
            if not seq.started:
                seq.cached, seq.started = hit, True
                self.hit_tokens += hit
                self.query_tokens += seq.request.input_count
            seq.prefilled = hit
            self.running.append(seq)
            budget -= self._prefill(seq, budget)
        if not self._batch:
            return None
        prefill = sum(n for _, n in self._batch)
        return cfg.step_base + prefill * cfg.per_prefill_token + len(self._batch) * cfg.per_sequence

    def _prefill(self, seq: Sequence, budget: int) -> int:
        n = min(budget, seq.request.input_count - seq.prefilled)
        self._batch.append((seq, n))
        return n

    def end_step(self) -> list[Emission]:
        out = []
        live = {id(s) for s in self.running}
        for seq, prefill in self._batch:
            if id(seq) not in live:
                continue
            if prefill:
                seq.prefilled += prefill
                if seq.prefilled < seq.request.input_count:
                    continue
                self._store(seq.request)
            seq.generated += 1
            done = seq.generated >= seq.target
            if done:
                self.running.remove(seq)
            out.append(Emission(seq, 1, done))
        self._batch = []
        return out
