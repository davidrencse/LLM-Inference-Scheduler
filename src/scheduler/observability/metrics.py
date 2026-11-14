from __future__ import annotations

from collections.abc import Iterable

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from scheduler.core.observer import DecisionInfo, LeaseClosed, Observer
from scheduler.core.scheduler import SchedulerCore
from scheduler.core.types import ClientTerminal, EngineEvent, Request, WorkerState

_LATENCY = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
_FAST = (5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2)


class MetricsObserver(Observer):
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.rejections = Counter("sched_rejections", "Requests rejected before queueing", ["reason"], registry=r)
        self.requests = Counter(
            "sched_requests", "Admitted requests by client-visible end", ["slo_class", "state"], registry=r
        )
        self.decisions = Counter("sched_dispatch", "Dispatch decisions", ["replica", "feasible"], registry=r)
        self.decision_seconds = Histogram(
            "sched_decision_seconds", "Time to score and reserve one request", buckets=_FAST, registry=r
        )
        self.queue_seconds = Histogram(
            "sched_queue_wait_seconds", "Arrival to reservation", ["slo_class"], buckets=_LATENCY, registry=r
        )
        self.tokenize_seconds = Histogram(
            "sched_tokenize_seconds", "Render, tokenize and hash", buckets=(*_FAST, 0.1, 0.5), registry=r
        )
        self.leases = Counter("sched_lease_closed", "Lease releases by evidence", ["replica", "why"], registry=r)
        self.ttft = Histogram(
            "sched_engine_ttft_seconds", "Handoff to first token", ["replica"], buckets=_LATENCY, registry=r
        )
        self.hint_tokens = Counter("sched_hint_tokens", "Prompt tokens hinted as cached", registry=r)
        self.cached_tokens = Counter("sched_engine_cached_tokens", "Engine-reported cached tokens", registry=r)
        self.prompt_tokens = Counter("sched_prompt_tokens", "Prompt tokens of finished leases", registry=r)
        self.output_tokens = Counter("sched_output_tokens", "Generated tokens received", registry=r)
        self.transitions = Counter("sched_worker_transitions", "Worker states", ["replica", "state"], registry=r)
        self.late = Counter("sched_late_events", "Unmatched engine events ignored", registry=r)

    def decision(self, info: DecisionInfo) -> None:
        feasible = {True: "yes", False: "no", None: "unscored"}[info.choice.predicted_feasible]
        self.decisions.labels(info.lease.replica_id, feasible).inc()
        self.decision_seconds.observe(info.seconds)
        self.queue_seconds.labels(info.request.slo.name).observe(info.lease.started_at - info.request.arrival)

    def lease_closed(self, info: LeaseClosed) -> None:
        rec = info.record
        self.leases.labels(rec.lease.replica_id, info.why).inc()
        if rec.first_token_at is not None and rec.handoff_at is not None:
            self.ttft.labels(rec.lease.replica_id).observe(rec.first_token_at - rec.handoff_at)
            self.prompt_tokens.inc(rec.request.input_count)
            self.hint_tokens.inc(rec.predicted_hit)
            self.cached_tokens.inc(info.cached_tokens or 0)
            self.output_tokens.inc(rec.generated)

    def client_terminal(self, request: Request, effect: ClientTerminal, now: float) -> None:
        self.requests.labels(request.slo.name, effect.state.value).inc()

    def worker_state(self, replica_id: str, old: WorkerState, new: WorkerState, reason: str) -> None:
        self.transitions.labels(replica_id, new.value).inc()

    def late_event(self, event: EngineEvent) -> None:
        self.late.inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)


class CoreCollector(Collector):
    def __init__(self, core: SchedulerCore) -> None:
        self._core = core

    def collect(self) -> Iterable[Metric]:
        core = self._core
        for name, doc, value in (
            ("sched_queue_requests", "Queued requests", core.queue.count),
            ("sched_queue_bytes", "Queued bytes", core.queue.size_bytes),
            ("sched_tombstones", "Retained lease tombstones", core.ledger.tombstone_count),
        ):
            yield GaugeMetricFamily(name, doc, value=float(value))
        leases = GaugeMetricFamily("sched_outstanding_leases", "Ledger leases", labels=["replica"])
        work = GaugeMetricFamily("sched_outstanding_work", "Estimated remaining work", labels=["replica"])
        cap = GaugeMetricFamily("sched_outstanding_cap", "Adaptive lease cap", labels=["replica"])
        hints = GaugeMetricFamily("sched_prefix_hint_blocks", "Residency hints", labels=["replica"])
        state = GaugeMetricFamily("sched_worker_state", "1 for the current state", labels=["replica", "state"])
        exact = GaugeMetricFamily("sched_residency_known", "Exact cache state in use", labels=["replica"])
        residency = core.index.residency
        for rid, w in core.workers.items():
            load = core.ledger.load(rid)
            leases.add_metric([rid], load.count)
            work.add_metric([rid], core.work.work(load.prefill, load.decode))
            cap.add_metric([rid], w.cap)
            hints.add_metric([rid], core.index.size(rid))
            exact.add_metric([rid], float(residency is not None and residency.known(rid)))
            for s in WorkerState:
                state.add_metric([rid, s.value], float(w.state is s))
        yield from (leases, work, cap, hints, exact, state)
