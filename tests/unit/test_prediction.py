from __future__ import annotations

import math

import numpy as np
import pytest

from scheduler.core.types import Outcome
from scheduler.prediction.cost import predict
from scheduler.prediction.length import (
    FrozenLengthPredictor,
    LengthObservation,
    OnlineLengthPredictor,
    censoring_report,
)
from scheduler.prediction.profile import LatencyProfile, Sample, fit_profile
from tests.helpers import make_candidate, make_request

CURVED = LatencyProfile((0.0, 1e-3, 1e-3, 0, 0, 0), (0.01, 1e-3, 0, 1e-5), 32, "synthetic")


def test_hit_and_miss_are_mixed_after_prediction():
    snap = make_candidate(0, outstanding=4).snapshot
    r = make_request(n=1000)
    miss, hit = predict(CURVED, r, snap, 0, 0, False), predict(CURVED, r, snap, 800, 1.0, False)
    mixed = predict(CURVED, r, snap, 800, 0.25, False)
    assert mixed.first_token == pytest.approx(0.25 * hit.first_token + 0.75 * miss.first_token)
    assert mixed.tpot == pytest.approx(0.25 * hit.tpot + 0.75 * miss.tpot)
    assert predict(CURVED, r, snap, 800, 0.0, False).first_token == miss.first_token


def test_completion_counts_tokens_after_the_first():
    t = predict(CURVED, make_request(), make_candidate(0).snapshot, 0, 0, False)
    assert t.completion(1, 0.5) == pytest.approx(t.first_token + 0.5)
    assert t.completion(11, 0) == pytest.approx(t.first_token + 10 * t.tpot)


def test_fit_recovers_a_known_surface_and_reports_holdout(tmp_path):
    truth = LatencyProfile((0.02, 2e-4, 1e-6, 3e-4, 2e-3, 0.05), (0.01, 6e-4, 1e-6, 0), 16, "synthetic")
    rng = np.random.default_rng(0)

    def sample() -> Sample:
        u, p, a = rng.uniform(10, 2000), rng.uniform(0, 5000), float(rng.integers(0, 40))
        ttft, tpot = truth.predict(u, p, a)
        return Sample(u, p, a, ttft * rng.normal(1, 0.02), tpot * rng.normal(1, 0.02))

    fitted = fit_profile(
        [sample() for _ in range(800)], [sample() for _ in range(200)], batch_knee=16, source="synthetic"
    )
    assert fitted.holdout["ttft_median_ape"] < 0.05 and fitted.holdout["tpot_median_ape"] < 0.05
    assert min(*fitted.ttft_coef, *fitted.tpot_coef) >= 0
    fitted.save(tmp_path / "p.json")
    assert LatencyProfile.load(tmp_path / "p.json") == fitted


def obs(generated: int, outcome: Outcome = Outcome.NATURAL) -> LengthObservation:
    return LengthObservation("c", 100, 1000, generated, outcome)


def test_censored_lengths_are_not_treated_as_completions():
    data = [obs(100)] * 30 + [obs(5, Outcome.CANCELLED)] * 100 + [obs(7, Outcome.TIMEOUT)] * 100
    p = FrozenLengthPredictor.fit(data)
    assert p.predict("c", 100, 1000) == 100
    assert p.predict("c", 100, 40) == 40
    assert p.predict("unknown", 100, 1000) == 256


def test_frozen_ignores_outcomes_and_online_uses_only_seen_ones():
    frozen = FrozenLengthPredictor.fit([obs(100)] * 30)
    online = OnlineLengthPredictor(frozen, min_count=5)
    for _ in range(5):
        assert online.predict("c", 100, 1000) == 100
        frozen.observe(obs(10))
        online.observe(obs(10))
        online.observe(obs(1, Outcome.FAILURE))
    assert frozen.predict("c", 100, 1000) == 100
    assert online.predict("c", 100, 1000) == 10


def test_censoring_report_exposes_missing_long_requests():
    rows = [(obs(10), 50.0)] * 8 + [(obs(3, Outcome.TIMEOUT), 50.0)] * 2
    (entry,) = censoring_report(rows).values()
    assert entry["served_fraction"] == 0.8 and entry["timeout"] == 2 and entry["bias_on_served"] == 40
    (empty,) = censoring_report([(obs(3, Outcome.CANCELLED), 1.0)]).values()
    assert math.isnan(empty["bias_on_served"])
