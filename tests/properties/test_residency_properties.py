from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.cache.residency import ResidencyTracker

KEYER = PrefixKeyer(b"0123456789abcdef", 1)
SCOPE = KeyScope("g", "m", "t", "e")
SALT = KEYER.cache_salt("g")
paths = st.lists(st.integers(0, 2), min_size=1, max_size=5)
operations = st.lists(
    st.tuples(st.sampled_from(["store", "remove", "clear", "lose", "restart"]), paths), max_size=60
)


@settings(max_examples=300, deadline=None)
@given(operations, paths)
def test_known_state_always_equals_the_engine(ops, query):
    tracker = ResidencyTracker(KEYER, {SALT: KEYER.root(SCOPE)})
    tracker.track("r")
    engine: set[tuple[int, ...]] = set()
    seq, lost = 0, False
    for op, path in ops:
        events = []
        if op == "restart":
            engine, seq, lost = set(), 0, False
        elif op == "clear":
            engine = set()
            events = [{"type": "AllBlocksCleared"}]
        elif op == "remove":
            block = tuple(path)
            leaf = not any(b[: len(block)] == block and b != block for b in engine)
            if block in engine and leaf:
                engine.discard(block)
                events = [{"type": "BlockRemoved", "block_hashes": [bytes(block)], "medium": "GPU"}]
        else:
            for n in range(1, len(path) + 1):
                block = tuple(path[:n])
                if block not in engine:
                    engine.add(block)
                    events.append(
                        {
                            "type": "BlockStored",
                            "block_hashes": [bytes(block)],
                            "parent_block_hash": bytes(block[:-1]) if n > 1 else None,
                            "token_ids": [block[-1]],
                            "block_size": 1,
                            "medium": "GPU",
                            "extra_keys": [[SALT]] if n == 1 else None,
                        }
                    )
        if op == "lose":
            lost = True
        else:
            tracker.apply("r", seq, events)
            if op == "clear":
                lost = False
            assert tracker.known("r") == (not lost)
        seq += 1
        if tracker.known("r") and not lost:
            expected = 0
            while expected < len(query) and tuple(query[: expected + 1]) in engine:
                expected += 1
            assert tracker.matched_blocks("r", KEYER.keys(query, SCOPE)) == expected
            assert tracker.size("r") == len(engine)
