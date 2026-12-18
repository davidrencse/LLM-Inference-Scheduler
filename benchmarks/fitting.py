from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from scheduler.core.types import Outcome
from scheduler.observability.trace import profile_sample
from scheduler.prediction.length import (
    FrozenLengthPredictor,
    LengthObservation,
    censoring_report,
)
from scheduler.prediction.profile import LatencyProfile, fit_profile

ADAPTIVE = "joint_feasibility"


def fit_from_traces(
    train: Iterable[dict[str, Any]],
    holdout: Iterable[dict[str, Any]],
    *,
    batch_knee: float,
    source: str,
    config_id: str = "",
) -> tuple[LatencyProfile, FrozenLengthPredictor, dict[str, Any]]:
    train, holdout = list(train), list(holdout)

    def lengths(rows: Iterable[dict[str, Any]]) -> list[LengthObservation]:
        return [
            LengthObservation(
                r["slo_class"],
                r["input_tokens"],
                r["output_cap"],
                r["generated"],
                Outcome(r["outcome"]),
                r["elapsed"],
            )
            for r in rows
            if r["kind"] == "lease" and r["outcome"] is not None and r["why"] != "unsent"
        ]

    profile = fit_profile(
        [s for r in train if (s := profile_sample(r))],
        [s for r in holdout if (s := profile_sample(r))],
        batch_knee=batch_knee,
        source=source,
        model_config_id=config_id,
    )
    predictor = FrozenLengthPredictor.fit(lengths(train))
    held = lengths(holdout)
    censoring = censoring_report((o, predictor.predict(o.slo_class, o.input_count, o.output_cap)) for o in held)
    return profile, predictor, censoring
