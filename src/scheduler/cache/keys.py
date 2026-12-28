from __future__ import annotations

import hashlib
import hmac
import json
from array import array
from collections.abc import Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class KeyScope:
    trust_group: str
    model: str
    tokenizer: str
    engine: str
    adapter: str = ""


class PrefixKeyer:
    def __init__(self, secret: bytes, block_size: int) -> None:
        if len(secret) < 16:
            raise ValueError("prefix key secret must be at least 16 bytes")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self._secret = secret
        self.block_size = block_size
        # HMAC-SHA256 with the key schedule done once: hmac.digest repeats it, and an OpenSSL
        # algorithm fetch, for every block.
        pad = (hashlib.sha256(secret).digest() if len(secret) > 64 else secret).ljust(64, b"\0")
        self._inner = hashlib.sha256(bytes(b ^ 0x36 for b in pad))
        self._outer = hashlib.sha256(bytes(b ^ 0x5C for b in pad))
        self._roots: dict[KeyScope, bytes] = {}

    def root(self, scope: KeyScope) -> bytes:
        root = self._roots.get(scope)
        if root is None:
            encoded = json.dumps(asdict(scope), sort_keys=True).encode()
            root = self._roots[scope] = hmac.digest(self._secret, b"scope\0" + encoded, "sha256")
        return root

    def extend(self, parent: bytes, block: Sequence[int]) -> bytes:
        return hmac.digest(self._secret, parent + array("q", block).tobytes(), "sha256")

    def keys(self, tokens: Sequence[int], scope: KeyScope) -> tuple[bytes, ...]:
        parent = self.root(scope)
        data = array("q", tokens).tobytes()
        step = self.block_size * 8
        new_inner, new_outer = self._inner.copy, self._outer.copy
        out = []
        for i in range(0, len(data) - step + 1, step):
            inner = new_inner()
            inner.update(parent + data[i : i + step])
            outer = new_outer()
            outer.update(inner.digest())
            parent = outer.digest()
            out.append(parent)
        return tuple(out)

    def cache_salt(self, trust_group: str) -> str:
        return hmac.new(self._secret, b"salt\0" + trust_group.encode(), hashlib.sha256).hexdigest()


def max_reusable_tokens(prompt_len: int, block_size: int) -> int:
    return block_size * ((prompt_len - 1) // block_size) if prompt_len > 0 else 0
