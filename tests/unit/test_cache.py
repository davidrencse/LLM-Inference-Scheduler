from __future__ import annotations

import pytest

from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer, max_reusable_tokens

KEYER = PrefixKeyer(b"0123456789abcdef", 16)
SCOPE = KeyScope("g", "m", "t", "e")


@pytest.mark.parametrize(
    ("prompt", "reusable"), [(0, 0), (1, 0), (16, 0), (17, 16), (32, 16), (33, 32), (128, 112)]
)
def test_final_token_boundary(prompt, reusable):
    assert max_reusable_tokens(prompt, 16) == reusable


def test_keys_cover_full_blocks_and_chain():
    tokens = list(range(40))
    keys = KEYER.keys(tokens, SCOPE)
    assert len(keys) == 2
    assert KEYER.keys(tokens[:33], SCOPE) == keys
    changed = KEYER.keys([99, *tokens[1:]], SCOPE)
    assert changed[0] != keys[0] and changed[1] != keys[1]


def test_scope_and_secret_isolate_keys_and_salts():
    tokens = list(range(32))
    base = KEYER.keys(tokens, SCOPE)
    for other in (
        KeyScope("h", "m", "t", "e"),
        KeyScope("g", "m2", "t", "e"),
        KeyScope("g", "m", "t", "e", "lora"),
    ):
        assert not set(base) & set(KEYER.keys(tokens, other))
    assert not set(base) & set(PrefixKeyer(b"fedcba9876543210", 16).keys(tokens, SCOPE))
    assert KEYER.cache_salt("g") != KEYER.cache_salt("h")


def test_lookup_ttl_decay_and_reset():
    index = PrefixIndex(16, ttl=100)
    keys = KEYER.keys(list(range(64)), SCOPE)
    assert index.lookup("r", keys, 64, 0).confidence == 0
    index.learn("r", keys[:3], 0)
    hint = index.lookup("r", keys, 65, 0)
    assert hint.tokens == 48 and not hint.calibrated
    assert index.lookup("r", keys, 65, 50).confidence < hint.confidence
    assert index.lookup("r", keys, 65, 101).tokens == 0
    assert index.lookup("other", keys, 65, 0).tokens == 0
    index.reset("r")
    assert index.lookup("r", keys, 65, 0).tokens == 0


def test_hint_never_exceeds_the_recompute_boundary():
    index = PrefixIndex(16)
    keys = KEYER.keys(list(range(64)), SCOPE)
    index.learn("r", keys, 0)
    assert index.lookup("r", keys, 64, 0).tokens == 48


def test_request_level_evidence_calibrates_confidence():
    index = PrefixIndex(16, min_evidence=20)
    keys = KEYER.keys(list(range(64)), SCOPE)
    index.learn("r", keys, 0)
    for i in range(40):
        index.observe("r", 48, 0.0, 48 if i % 2 else 0)
    hint = index.lookup("r", keys, 64, 0)
    assert hint.calibrated and hint.confidence == pytest.approx(0.5)


def test_disabled_index_gives_no_hints():
    index = PrefixIndex(16, enabled=False)
    keys = KEYER.keys(list(range(64)), SCOPE)
    index.learn("r", keys, 0)
    assert index.lookup("r", keys, 64, 0).tokens == 0
