"""The optimized paths must agree with the plain definitions they replace."""

from __future__ import annotations

import hmac
import random
from array import array

import pytest

from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.core.ledger import LeaseRecord, Ledger
from scheduler.core.types import Lease, LeaseKey, Request, SLOClass
from scheduler.prediction.profile import LatencyProfile


@pytest.mark.parametrize("secret_size", [16, 63, 64, 65, 200])
@pytest.mark.parametrize("length", [0, 15, 16, 17, 500])
def test_prefix_keys_are_plain_chained_hmac(secret_size: int, length: int) -> None:
    rng = random.Random(length)
    secret, tokens = rng.randbytes(secret_size), [rng.randrange(2**40) for _ in range(length)]
    keyer, scope = PrefixKeyer(secret, 16), KeyScope("g", "m", "t", "e")
    parent, expected = keyer.root(scope), []
    for i in range(0, length - 15, 16):
        parent = hmac.digest(secret, parent + array("q", tokens[i : i + 16]).tobytes(), "sha256")
        expected.append(parent)
    assert keyer.keys(tokens, scope) == tuple(expected)
    assert keyer.root(scope) != keyer.root(KeyScope("other", "m", "t", "e"))


def test_running_load_matches_a_recount() -> None:
    rng, ledger, live = random.Random(3), Ledger(10.0, 100), []
    slo = SLOClass("c", 1.0, 0.05, 1e6)
    for i in range(3000):
        action = rng.random()
        if action < 0.3 or not live:
            tokens, predicted = tuple(range(rng.randrange(1, 50))), rng.choice([1.0, 7.0, 33.3])
            request = Request(f"q{i}", "t", 0.0, 1e6, "m", tokens, 64, predicted, (), slo)
            lease = Lease(LeaseKey(request.request_id, 1), rng.choice("ab"), 1, 1.0, float(i), 1e6)
            live.append(LeaseRecord(lease, request, float(len(tokens))))
            ledger.reserve(live[-1])
        elif action < 0.75:
            ledger.progress(rng.choice(live), rng.randrange(1, 9))
        else:
            rec = live.pop(rng.randrange(len(live)))
            assert ledger.release(rec.lease.key, 1, float(i), "terminal") is rec
        for replica in "ab":
            held, load = [r for r in live if r.lease.replica_id == replica], ledger.load(replica)
            assert (load.count, load.footprint) == (len(held), sum(r.footprint_tokens for r in held))
            assert load.prefill == pytest.approx(sum(r.remaining_prefill for r in held), abs=1e-6)
            assert load.decode == pytest.approx(sum(r.remaining_decode for r in held), abs=1e-6)
            since = i - rng.randrange(50)
            assert ledger.started_since(replica, since) == sum(r.lease.started_at >= since for r in held)


def test_predict_is_the_dot_product_with_the_fitted_features() -> None:
    profile = LatencyProfile((0.03, 2e-4, 1e-6, 2e-4, 1e-3, 0.05), (0.01, 5e-4, 1e-6, 1e-7), 8, "test")
    for args in [(100, 0.0, 0), (0, 512.0, 7), (900, 40.0, 8), (900, 40.0, 30)]:
        ttft, tpot = profile.predict(*args)
        f, t = profile.ttft_features(*args, 8), profile.tpot_features(*args, 8)
        assert ttft == pytest.approx(sum(c * x for c, x in zip(profile.ttft_coef, f, strict=True)))
        assert tpot == pytest.approx(sum(c * x for c, x in zip(profile.tpot_coef, t, strict=True)))


def test_lookup_finds_the_longest_held_prefix_under_eviction() -> None:
    rng, index, held = random.Random(5), PrefixIndex(1, max_blocks=40, ttl=30.0), {}
    chains = [tuple(f"{c}:{i}".encode() for i in range(20)) for c in range(6)]
    for step in range(500):
        keys = rng.choice(chains)[: rng.randrange(1, 21)]
        index.learn("r", keys, float(step))
        for key in reversed(keys):
            held.pop(key, None)
            held[key] = step
        while len(held) > 40:
            del held[next(iter(held))]
        now, probe = step + rng.randrange(40), rng.choice(chains)
        expected = next((i for i, k in enumerate(probe) if k not in held or now - held[k] > 30), len(probe))
        assert index.lookup("r", probe, 1000, float(now)).tokens == expected
