from __future__ import annotations

import hashlib
import hmac
import json
import logging
import queue
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scheduler.core.observer import DecisionInfo, LeaseClosed, Observer
from scheduler.core.types import ClientTerminal, EngineEvent, LeaseKey, Request, WorkerState
from scheduler.prediction.length import LengthObservation, LengthPredictor
from scheduler.prediction.profile import Sample

log = logging.getLogger("scheduler")


def anonymize(secret: bytes, value: str) -> str:
    return hmac.new(secret, value.encode(), hashlib.sha256).hexdigest()[:16]


class FanOut(Observer):
    def __init__(self, observers: Sequence[Observer]) -> None:
        self._all = tuple(observers)

    def decision(self, info: DecisionInfo) -> None:
        for o in self._all:
            o.decision(info)

    def lease_closed(self, info: LeaseClosed) -> None:
        for o in self._all:
            o.lease_closed(info)

    def client_terminal(self, request: Request, effect: ClientTerminal, now: float) -> None:
        for o in self._all:
            o.client_terminal(request, effect, now)

    def worker_state(self, replica_id: str, old: WorkerState, new: WorkerState, reason: str) -> None:
        for o in self._all:
            o.worker_state(replica_id, old, new, reason)

    def late_event(self, event: EngineEvent) -> None:
        for o in self._all:
            o.late_event(event)


class LengthFeedback(Observer):
    def __init__(self, predictor: LengthPredictor) -> None:
        self._predictor = predictor

    def lease_closed(self, info: LeaseClosed) -> None:
        obs = length_observation(info)
        if obs is not None:
            self._predictor.observe(obs)


def length_observation(info: LeaseClosed) -> LengthObservation | None:
    rec = info.record
    if info.outcome is None or info.why == "unsent":
        return None
    r, elapsed = rec.request, info.at - rec.lease.started_at
    return LengthObservation(r.slo.name, r.input_count, r.output_cap, rec.generated, info.outcome, elapsed)


class TraceObserver(Observer):
    def __init__(self, sink: Callable[[dict[str, Any]], None], secret: bytes, sample: float = 1.0) -> None:
        self._sink, self._secret, self._sample = sink, secret, sample
        self._open: dict[LeaseKey, DecisionInfo] = {}

    def _anonymous(self, value: str) -> str:
        return anonymize(self._secret, value)

    def decision(self, info: DecisionInfo) -> None:
        digest = hmac.digest(self._secret, info.request.request_id.encode(), "sha256")
        if int.from_bytes(digest[:4], "big") < self._sample * 2**32:
            self._open[info.lease.key] = info

    def lease_closed(self, info: LeaseClosed) -> None:
        d = self._open.pop(info.record.lease.key, None)
        if d is None:
            return
        rec, r, snap = info.record, d.request, d.choice.candidate.snapshot
        timing = d.choice.candidate.timing
        first, handoff, last = rec.first_token_at, rec.handoff_at, rec.last_token_at
        ttft = first - handoff if first is not None and handoff is not None else None
        tpot = (last - first) / (rec.generated - 1) if first and last and rec.generated > 1 else None
        self._sink(
            {
                "kind": "lease",
                "request": self._anonymous(r.request_id),
                "tenant": self._anonymous(r.tenant_id),
                "attempt": rec.lease.key.attempt,
                "slo_class": r.slo.name,
                "replica": rec.lease.replica_id,
                "incarnation": rec.lease.incarnation,
                "input_tokens": r.input_count,
                "output_cap": r.output_cap,
                "predicted_output": r.predicted_output,
                "generated": rec.generated,
                "why": info.why,
                "outcome": info.outcome,
                "reserved_at": rec.lease.started_at,
                "queue_wait": rec.lease.started_at - r.arrival,
                "ttft": ttft,
                "tpot": tpot,
                "elapsed": info.at - rec.lease.started_at,
                "outstanding": snap.outstanding,
                "outstanding_prefill": snap.outstanding_prefill,
                "hint_tokens": rec.predicted_hit,
                "hint_confidence": d.choice.candidate.hit_confidence,
                "cached_tokens": info.cached_tokens,
                "predicted_ttft": timing.first_token if timing else None,
                "predicted_tpot": timing.tpot if timing else None,
                "feasible": d.choice.predicted_feasible,
                "candidates": d.candidates,
                "decision_seconds": d.seconds,
                "reserved_work": rec.lease.reserved_work,
                "executed_work": info.executed_work,
                "evidence_complete": info.evidence_complete,
            }
        )

    def worker_state(self, replica_id: str, old: WorkerState, new: WorkerState, reason: str) -> None:
        self._sink({"kind": "worker", "replica": replica_id, "from": old, "to": new, "reason": reason})


def profile_sample(record: dict[str, Any]) -> Sample | None:
    if record["kind"] != "lease" or not record["evidence_complete"] or record["ttft"] is None:
        return None
    return Sample(
        uncached=record["input_tokens"] - record["cached_tokens"],
        outstanding_prefill=record["outstanding_prefill"],
        outstanding=record["outstanding"],
        ttft=record["ttft"],
        tpot=record["tpot"],
    )


class JsonlSink:
    def __init__(self, path: Path, maxsize: int = 10_000) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize)
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, args=(path,), name="traces", daemon=True)
        self._thread.start()

    def __call__(self, record: dict[str, Any]) -> None:
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _run(self, path: Path) -> None:
        with path.open("a", encoding="utf-8") as f:
            while (record := self._queue.get()) is not None:
                f.write(json.dumps(record) + "\n")
                if self._queue.empty():
                    f.flush()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5)
        if self.dropped:
            log.warning("%d trace records were dropped", self.dropped)
