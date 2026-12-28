from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Sample:
    uncached: float
    outstanding_prefill: float
    outstanding: float
    ttft: float
    tpot: float | None


@dataclass(frozen=True)
class LatencyProfile:
    ttft_coef: tuple[float, ...]
    tpot_coef: tuple[float, ...]
    batch_knee: float
    source: str
    model_config_id: str = ""
    holdout: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def ttft_features(uncached: float, prefill: float, active: float, knee: float) -> tuple[float, ...]:
        return (1.0, uncached, uncached * active, prefill, active, max(0.0, active + 1 - knee))

    @staticmethod
    def tpot_features(uncached: float, prefill: float, active: float, knee: float) -> tuple[float, ...]:
        return (1.0, min(active, knee), prefill, uncached)

    def predict(self, uncached: float, prefill: float, active: float) -> tuple[float, float]:
        # The dot product with ttft_features and tpot_features, written out: this runs twice
        # per replica per decision.
        f0, f1, f2, f3, f4, f5 = self.ttft_coef
        t0, t1, t2, t3 = self.tpot_coef
        knee = self.batch_knee
        over = active + 1 - knee
        ttft = f0 + f1 * uncached + f2 * (uncached * active) + f3 * prefill + f4 * active
        if over > 0:
            ttft += f5 * over
        return ttft, t0 + t1 * (active if active < knee else knee) + t2 * prefill + t3 * uncached

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LatencyProfile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["ttft_coef"], raw["tpot_coef"] = tuple(raw["ttft_coef"]), tuple(raw["tpot_coef"])
        return cls(**raw)


DEFAULT_PROFILE = LatencyProfile(
    ttft_coef=(0.03, 2e-4, 0.0, 2e-4, 1e-3, 0.05),
    tpot_coef=(0.01, 5e-4, 1e-6, 0.0),
    batch_knee=32,
    source="conservative-default",
)


def _nnls(x: Array, y: Array, iters: int = 5000) -> Array:
    scale = np.sqrt((x**2).mean(axis=0))
    used = scale > 0
    xs = x[:, used] / scale[used]
    g, h = xs.T @ xs / len(y), xs.T @ y / len(y)
    w = np.zeros(xs.shape[1])
    for _ in range(iters):
        before = w.copy()
        for j in range(len(w)):
            w[j] = max(0.0, w[j] + (h[j] - g[j] @ w) / g[j, j])
        if np.abs(w - before).max() <= 1e-10 * max(1.0, np.abs(w).max()):
            break
    out = np.zeros(x.shape[1])
    out[used] = w / scale[used]
    return out


def _fit(x: Array, y: Array) -> Array:
    w = 1.0 / np.maximum(y, max(1e-6, float(np.median(y)) * 0.25))
    return _nnls(x * w[:, None], y * w)


def _errors(pred: Array, y: Array, name: str) -> dict[str, float]:
    err = pred - y
    return {
        f"{name}_mae": float(np.abs(err).mean()),
        f"{name}_bias": float(err.mean()),
        f"{name}_median_ape": float(np.median(np.abs(err) / np.maximum(y, 1e-6))),
        f"{name}_p90_ape": float(np.quantile(np.abs(err) / np.maximum(y, 1e-6), 0.9)),
    }


def fit_profile(
    train: Sequence[Sample],
    holdout: Sequence[Sample],
    *,
    batch_knee: float,
    source: str,
    model_config_id: str = "",
) -> LatencyProfile:
    if len(train) < 20 or not holdout:
        raise ValueError("need at least 20 training samples and a nonempty held-out set")

    def design(samples: Sequence[Sample]) -> tuple[Array, Array, Array, Array]:
        decoded = [s for s in samples if s.tpot is not None]

        def args(s: Sample) -> tuple[float, float, float, float]:
            return s.uncached, s.outstanding_prefill, s.outstanding, batch_knee

        return (
            np.array([LatencyProfile.ttft_features(*args(s)) for s in samples], dtype=float),
            np.array([s.ttft for s in samples], dtype=float),
            np.array([LatencyProfile.tpot_features(*args(s)) for s in decoded], dtype=float).reshape(-1, 4),
            np.array([s.tpot for s in decoded], dtype=float),
        )

    xf, yf, xt, yt = design(train)
    if len(yt) < 20:
        raise ValueError("need at least 20 multi-token training samples")
    cf, ct = _fit(xf, yf), _fit(xt, yt)
    hxf, hyf, hxt, hyt = design(holdout)
    errors = _errors(hxf @ cf, hyf, "ttft") | {"n_train": float(len(train)), "n_holdout": float(len(holdout))}
    if len(hyt):
        errors |= _errors(hxt @ ct, hyt, "tpot")
    return LatencyProfile(
        tuple(map(float, cf)), tuple(map(float, ct)), batch_knee, source, model_config_id, errors
    )
