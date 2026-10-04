from __future__ import annotations

import pytest

from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.cache.residency import ResidencyTracker

KEYER = PrefixKeyer(b"0123456789abcdef", 4)
SCOPES = {g: KeyScope(g, "m", "t", "e") for g in ("g", "h")}
SALT = {g: KEYER.cache_salt(g) for g in SCOPES}
TOKENS = list(range(16))


def stored(blocks, tokens, parent=None, group="g", **over):
    first = [SALT[group]] if parent is None else None
    return {
        "type": "BlockStored",
        "block_hashes": blocks,
        "parent_block_hash": parent,
        "token_ids": tokens,
        "block_size": 4,
        "lora_id": None,
        "lora_name": None,
        "medium": "GPU",
        "extra_keys": [first, *[None] * (len(blocks) - 1)],
        **over,
    }


def removed(*blocks, **over):
    return {"type": "BlockRemoved", "block_hashes": list(blocks), "medium": "GPU", **over}


@pytest.fixture
def tracker():
    t = ResidencyTracker(KEYER, {SALT[g]: KEYER.root(s) for g, s in SCOPES.items()})
    t.track("r")
    return t


def matched(t, group="g", tokens=TOKENS):
    return t.matched_blocks("r", KEYER.keys(tokens, SCOPES[group]))


def test_engine_blocks_map_to_router_keys(tracker):
    tracker.apply("r", 0, [stored([b"a", b"b"], TOKENS[:8])])
    tracker.apply("r", 1, [stored([b"c"], TOKENS[8:12], parent=b"b")])
    assert tracker.known("r") and matched(tracker) == 3
    assert matched(tracker, "h") == 0
    tracker.apply("r", 2, [removed(b"b")])
    assert matched(tracker) == 1 and tracker.size("r") == 2


def test_gap_makes_the_replica_unknown_until_a_clear_or_restart(tracker):
    tracker.apply("r", 0, [stored([b"a"], TOKENS[:4])])
    tracker.apply("r", 2, [stored([b"b"], TOKENS[4:8], parent=b"a")])
    assert not tracker.known("r") and tracker.size("r") == 0
    tracker.apply("r", 3, [stored([b"a"], TOKENS[:4])])
    assert not tracker.known("r")
    tracker.apply("r", 4, [{"type": "AllBlocksCleared"}, stored([b"a"], TOKENS[:4])])
    assert tracker.known("r") and matched(tracker) == 1
    tracker.apply("r", 0, [])
    assert tracker.known("r") and matched(tracker) == 0


def test_joining_late_is_unknown_and_duplicates_are_ignored(tracker):
    tracker.apply("r", 7, [stored([b"a"], TOKENS[:4])])
    assert not tracker.known("r")
    tracker.apply("r", 0, [stored([b"a"], TOKENS[:4])])
    tracker.apply("r", 1, [removed(b"a")])
    tracker.apply("r", 1, [stored([b"a"], TOKENS[:4])])
    assert matched(tracker) == 0


@pytest.mark.parametrize(
    "event",
    [
        stored([b"a"], TOKENS[:4], medium="CPU"),
        stored([b"a"], TOKENS[:4], locality="REMOTE"),
        stored([b"a"], TOKENS[:4], group_idx=1),
        stored([b"a"], TOKENS[:4], lora_name="x"),
        stored([b"a"], TOKENS[:4], extra_keys=None),
        stored([b"a"], TOKENS[:4], extra_keys=[["unknown-salt"]]),
        stored([b"a"], TOKENS[:4], parent=b"missing"),
        stored([b"a"], TOKENS[:2], block_size=2),
    ],
)
def test_unmappable_blocks_are_never_claimed(tracker, event):
    tracker.apply("r", 0, [event])
    assert tracker.known("r") and tracker.size("r") == 0


@pytest.mark.parametrize(
    "event", [{"type": "Malformed"}, {"type": "BlockStored"}, stored([b"a", b"b"], TOKENS[:4])]
)
def test_malformed_events_drop_exactness(tracker, event):
    tracker.apply("r", 0, [event])
    assert not tracker.known("r")


def test_state_is_bounded():
    t = ResidencyTracker(KEYER, {SALT["g"]: KEYER.root(SCOPES["g"])}, max_blocks=2)
    t.track("r")
    t.apply("r", 0, [stored([b"a", b"b", b"c"], TOKENS[:12])])
    assert not t.known("r")


def test_index_prefers_exact_state_and_falls_back(tracker):
    index = PrefixIndex(4, residency=tracker)
    keys = KEYER.keys(TOKENS, SCOPES["g"])
    index.learn("r", keys, 0.0)
    assert index.lookup("r", keys, 17, 0.0).tokens == 16
    tracker.apply("r", 0, [stored([b"a"], TOKENS[:4])])
    exact = index.lookup("r", keys, 17, 0.0)
    assert exact.tokens == 4 and exact.confidence > 0.95 and not exact.calibrated
    for _ in range(40):
        index.observe("r", exact.tokens, exact.age, 0)
    assert index.lookup("r", keys, 17, 0.0).confidence < 0.1
    tracker.apply("r", 1, [removed(b"a")])
    assert index.lookup("r", keys, 17, 0.0).confidence == 0
    tracker.forget("r")
    assert index.lookup("r", keys, 17, 0.0).tokens == 16
    index.reset("r")
    assert index.lookup("r", keys, 17, 0.0).tokens == 0


def test_exact_match_respects_the_recompute_boundary(tracker):
    index = PrefixIndex(4, residency=tracker)
    tracker.apply("r", 0, [stored([b"a", b"b"], TOKENS[:8])])
    keys = KEYER.keys(TOKENS[:8], SCOPES["g"])
    assert index.lookup("r", keys, 8, 0.0).tokens == 4
