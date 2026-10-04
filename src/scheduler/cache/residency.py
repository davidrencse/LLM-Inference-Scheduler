from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .keys import PrefixKeyer

EngineHash = bytes | int


@dataclass(slots=True)
class _Replica:
    known: bool = False
    next_seq: int = 0
    by_hash: dict[EngineHash, bytes] = field(default_factory=dict)
    resident: set[bytes] = field(default_factory=set)

    def clear(self) -> None:
        self.by_hash.clear()
        self.resident.clear()


class ResidencyTracker:
    def __init__(self, keyer: PrefixKeyer, roots: Mapping[str, bytes], max_blocks: int = 500_000) -> None:
        self._keyer, self._roots, self._max_blocks = keyer, dict(roots), max_blocks
        self._replicas: dict[str, _Replica] = {}

    def track(self, replica_id: str) -> None:
        self._replicas.setdefault(replica_id, _Replica())

    def known(self, replica_id: str) -> bool:
        state = self._replicas.get(replica_id)
        return state is not None and state.known

    def size(self, replica_id: str) -> int:
        state = self._replicas.get(replica_id)
        return len(state.resident) if state else 0

    def forget(self, replica_id: str) -> None:
        state = self._replicas.get(replica_id)
        if state is not None:
            state.known = False
            state.clear()

    def matched_blocks(self, replica_id: str, keys: Sequence[bytes]) -> int:
        resident = self._replicas[replica_id].resident
        for i, key in enumerate(keys):
            if key not in resident:
                return i
        return len(keys)

    def apply(self, replica_id: str, seq: int, events: Iterable[Mapping[str, Any]]) -> None:
        state = self._replicas[replica_id]
        events = list(events)
        if seq == 0:
            state.clear()
            state.known = True
        elif state.known and seq < state.next_seq:
            return
        elif state.known and seq > state.next_seq:
            self.forget(replica_id)
        state.next_seq = seq + 1
        try:
            for event in events:
                self._apply_one(state, event)
        except (KeyError, TypeError, ValueError, IndexError):
            self.forget(replica_id)
        if len(state.by_hash) > self._max_blocks:
            self.forget(replica_id)

    def _apply_one(self, state: _Replica, event: Mapping[str, Any]) -> None:
        kind = event["type"]
        if kind == "AllBlocksCleared":
            state.clear()
            state.known = True
        elif not state.known:
            return
        elif kind == "BlockStored":
            if self._supported(event) and event["block_size"] == self._keyer.block_size:
                self._store(state, event)
        elif kind == "BlockRemoved":
            if self._supported(event):
                for block in event["block_hashes"]:
                    key = state.by_hash.pop(block, None)
                    if key is not None:
                        state.resident.discard(key)
        else:
            raise ValueError(f"unknown cache event {kind}")

    @staticmethod
    def _supported(event: Mapping[str, Any]) -> bool:
        return (
            event.get("medium") in (None, "GPU")
            and event.get("locality") in (None, "LOCAL")
            and event.get("group_idx") in (None, 0)
            and event.get("lora_id") is None
            and event.get("lora_name") is None
            and event.get("lookahead_token_ids") is None
        )

    def _store(self, state: _Replica, event: Mapping[str, Any]) -> None:
        hashes, tokens, size = event["block_hashes"], event["token_ids"], event["block_size"]
        if len(tokens) != len(hashes) * size:
            raise ValueError("token count does not match the stored blocks")
        extras = event.get("extra_keys") or [None] * len(hashes)
        parent_hash = event["parent_block_hash"]
        parent = None if parent_hash is None else state.by_hash.get(parent_hash)
        if parent_hash is not None and parent is None:
            return
        for i, block in enumerate(hashes):
            extra = list(extras[i] or ())
            if parent is None:
                if len(extra) != 1 or extra[0] not in self._roots:
                    return
                parent = self._roots[extra[0]]
            elif extra:
                return
            parent = self._keyer.extend(parent, tokens[i * size : (i + 1) * size])
            state.by_hash[block] = parent
            state.resident.add(parent)
