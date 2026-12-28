from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from scheduler.core.types import ReplicaSnapshot, Request

from .profile import LatencyProfile


@dataclass(frozen=True, slots=True)
class WorkModel:
    prefill_token: float = 1.0
    decode_token: float = 8.0

    def work(self, prefill_tokens: float, decode_tokens: float) -> float:
        return prefill_tokens * self.prefill_token + decode_tokens * self.decode_token


class TimingPrediction(NamedTuple):
    first_token: float
    tpot: float
    q: float
    calibrated: bool

    def completion(self, predicted_output: float, overhead: float) -> float:
        return self.first_token + max(0.0, predicted_output - 1) * self.tpot + overhead


def predict(
    profile: LatencyProfile, request: Request, snap: ReplicaSnapshot, hit: int, q: float, calibrated: bool
) -> TimingPrediction:
    p = request.input_count
    load = (snap.outstanding_prefill, snap.outstanding)
    f0, t0 = profile.predict(p, *load)
    if hit <= 0 or q <= 0:
        return TimingPrediction(f0, t0, 0.0, calibrated)
    fh, th = profile.predict(p - hit, *load)
    return TimingPrediction(q * fh + (1 - q) * f0, q * th + (1 - q) * t0, q, calibrated)
