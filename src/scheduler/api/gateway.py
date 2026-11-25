from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import sys
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

from fastapi import Request
from fastapi.responses import Response
from pydantic import ValidationError

from scheduler.admission.limits import Rejection, TenantConfig
from scheduler.cache.index import PrefixIndex
from scheduler.cache.keys import KeyScope, PrefixKeyer
from scheduler.cache.residency import ResidencyTracker
from scheduler.config import Config, secret
from scheduler.core.config import CoreConfig, ReplicaConfig
from scheduler.core.observer import Observer
from scheduler.core.runtime import RuntimeConfig, SchedulerRuntime
from scheduler.core.scheduler import SchedulerCore
from scheduler.core.types import Request as SchedRequest
from scheduler.core.types import SLOClass
from scheduler.observability.metrics import CoreCollector, MetricsObserver
from scheduler.observability.trace import FanOut, JsonlSink, LengthFeedback, TraceObserver
from scheduler.policies import make_policy
from scheduler.prediction.length import FrozenLengthPredictor, LengthPredictor, OnlineLengthPredictor
from scheduler.prediction.profile import DEFAULT_PROFILE, LatencyProfile
from scheduler.workers.base import WorkerAdapter
from scheduler.workers.control import SubprocessController
from scheduler.workers.vllm import VllmAdapter, VllmConfig

from .analyzer import Analyzer, AnalyzerBusy, load_tokenizer
from .errors import ApiError
from .schemas import ChatRequest
from .streaming import ChatStream

if TYPE_CHECKING:
    from scheduler.workers.events import CacheEventSubscriber

log = logging.getLogger("scheduler")


class Gateway:
    def __init__(self, cfg: Config, clock: Callable[[], float] = time.perf_counter) -> None:
        self.cfg, self.clock = cfg, clock
        self.slos = {n: SLOClass(n, s.ttft, s.tpot, s.deadline) for n, s in cfg.slo_classes.items()}
        self.tenants = {
            t.id: TenantConfig(
                tenant_id=t.id,
                weight=t.weight,
                trust_group=t.trust_group or f"tenant:{t.id}",
                slo_class=t.slo_class,
                allowed_classes=tuple(t.allowed_classes),
                max_queued=t.max_queued,
                max_queued_tokens=t.max_queued_tokens,
                max_outstanding=t.max_outstanding,
                requests_per_second=t.requests_per_second,
                tokens_per_second=t.tokens_per_second,
            )
            for t in cfg.tenants
        }
        self._keys = {t.key_digest(): t.id for t in cfg.tenants}
        if len(self._keys) != len(cfg.tenants):
            raise ValueError("two tenants share an API key")
        self._benchmark_token = secret(cfg.benchmark_token_env) if cfg.benchmark_token_env else None
        self._admin_token = secret(cfg.admin_token_env) if cfg.admin_token_env else None
        self._metrics_token = secret(cfg.metrics_token_env) if cfg.metrics_token_env else None

        m, prefix_secret = cfg.model, secret(cfg.prefix_secret_env).encode()
        self._keyer = PrefixKeyer(prefix_secret, m.block_size)
        self.analyzer = Analyzer(
            load_tokenizer(m.tokenizer),
            self._keyer,
            threads=cfg.server.tokenizer_threads,
            backlog=cfg.server.tokenizer_backlog,
        )
        p = cfg.prediction
        frozen = (
            FrozenLengthPredictor.load(p.lengths)
            if p.lengths
            else FrozenLengthPredictor(cold_start=p.cold_start_output)
        )
        self.lengths: LengthPredictor = OnlineLengthPredictor(frozen) if p.online else frozen
        policy = make_policy(cfg.policy.name, **cfg.policy.params)
        profile = LatencyProfile.load(p.profile) if p.profile else DEFAULT_PROFILE
        if policy.needs_timing and profile.source != "measured":
            log.warning("%s is using a %s latency profile, not a measured one", policy.name, profile.source)
        if profile.model_config_id not in ("", m.config_id):
            raise ValueError("the latency profile was measured on a different model configuration")

        self.metrics = MetricsObserver()
        self._sink = JsonlSink(cfg.server.trace_path) if cfg.server.trace_path else None
        observers: list[Observer] = [self.metrics, LengthFeedback(self.lengths)]
        if self._sink:
            observers.append(TraceObserver(self._sink, prefix_secret, cfg.server.trace_sample))

        self._controllers: list[SubprocessController] = []
        adapters, replicas = self._workers()
        residency = self._residency()
        self.index = PrefixIndex(
            m.block_size,
            ttl=cfg.cache.ttl,
            max_blocks=cfg.cache.max_blocks,
            enabled=cfg.cache.enabled,
            residency=residency,
        )
        core = SchedulerCore(
            CoreConfig(**{"model_config_id": m.config_id, "context_limit": m.context_limit, **cfg.scheduler}),
            list(self.tenants.values()),
            replicas,
            policy,
            self.index,
            now=clock(),
            profile=profile,
            incarnation_base=time.time_ns() // 1_000_000,
            observer=FanOut(observers),
        )
        self.runtime = SchedulerRuntime(core, adapters, RuntimeConfig(**cfg.runtime), clock)
        self.metrics.registry.register(CoreCollector(core))

    def scope(self, trust_group: str) -> KeyScope:
        m = self.cfg.model
        return KeyScope(trust_group, m.config_id, m.revision, m.engine_version)

    def _residency(self) -> ResidencyTracker | None:
        self._subscribers: list[CacheEventSubscriber] = []
        sources = [(r.id, r.events_endpoint, r.replay_endpoint) for r in self.cfg.replicas]
        if not self.cfg.cache.enabled or not any(endpoint for _, endpoint, _ in sources):
            return None
        from scheduler.workers.events import CacheEventSubscriber

        groups = {t.trust_group for t in self.tenants.values()}
        roots = {self._keyer.cache_salt(g): self._keyer.root(self.scope(g)) for g in groups}
        tracker = ResidencyTracker(self._keyer, roots)
        for replica_id, endpoint, replay in sources:
            if endpoint:
                self._subscribers.append(CacheEventSubscriber(tracker, replica_id, endpoint, replay))
        return tracker

    def _workers(self) -> tuple[dict[str, WorkerAdapter], list[ReplicaConfig]]:
        m = self.cfg.model
        adapters: dict[str, WorkerAdapter] = {}
        replicas = []
        for r in self.cfg.replicas:
            token = secret(self.cfg.shim_token_env) if r.shim else ""
            controller = None
            if r.command:
                env = {**r.env, **({"SCHED_SHIM_TOKEN": token} if r.shim else {})}
                command = [sys.executable if part == "{python}" else part for part in r.command]
                controller = SubprocessController(command, env)
            adapter = VllmAdapter(
                VllmConfig(
                    replica_id=r.id,
                    base_url=r.url,
                    model=m.name,
                    model_config_id=m.config_id,
                    engine_version=m.engine_version,
                    shim=r.shim,
                    shim_token=token,
                    api_key=secret(self.cfg.engine_key_env) if self.cfg.engine_key_env else None,
                    prompt_token_details=r.prompt_token_details,
                    kv_capacity_tokens=r.kv_capacity_tokens,
                ),
                salt_for=self._keyer.cache_salt,
                controller=controller,
                clock=self.clock,
            )
            adapters[r.id] = adapter
            if controller:
                self._controllers.append(controller)
            c = adapter.capabilities
            replicas.append(ReplicaConfig(r.id, c.confirm_cancel, c.prove_drain, c.restart))
        return adapters, replicas

    async def start(self) -> None:
        for controller in self._controllers:
            await controller.start()
        for subscriber in self._subscribers:
            subscriber.start()
        await self.runtime.start()

    async def stop(self) -> None:
        await self.runtime.stop()
        for subscriber in self._subscribers:
            await subscriber.stop()
        for controller in self._controllers:
            await controller.stop()
        self.analyzer.close()
        if self._sink:
            self._sink.close()

    @staticmethod
    def bearer(request: Request) -> str:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        return token.strip() if scheme.lower() == "bearer" else ""

    def authenticate(self, request: Request) -> TenantConfig:
        tenant = self._keys.get(hashlib.sha256(self.bearer(request).encode()).hexdigest())
        if tenant is None:
            raise ApiError(401, "invalid_api_key")
        return self.tenants[tenant]

    def is_benchmark(self, request: Request) -> bool:
        given = request.headers.get("x-benchmark-token")
        if given is None:
            return False
        if self._benchmark_token is None or not _same(given, self._benchmark_token):
            raise ApiError(403, "benchmark_mode_denied")
        return True

    def require(self, request: Request, token: str | None) -> None:
        if token is None:
            raise ApiError(404, "not_found")
        if not _same(self.bearer(request), token):
            raise ApiError(403, "forbidden")

    async def read_body(self, request: Request) -> bytes:
        limit = self.cfg.server.max_body_bytes
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            raise ApiError(413, "body_too_large")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > limit:
                raise ApiError(413, "body_too_large")
        return bytes(body)

    def slo_for(self, tenant: TenantConfig, request: Request) -> SLOClass:
        name = request.headers.get("x-slo-class", tenant.slo_class)
        if name != tenant.slo_class and name not in tenant.allowed_classes:
            raise ApiError(403, "slo_class_not_allowed")
        return self.slos[name]

    async def chat(self, request: Request) -> Response:
        arrival = self.clock()
        tenant, benchmark = self.authenticate(request), self.is_benchmark(request)
        slo = self.slo_for(tenant, request)
        try:
            async with asyncio.timeout(slo.deadline):
                raw = await self.read_body(request)
                parsed = self._parse(raw, benchmark)
                started = time.perf_counter()
                tokens, keys = await self._analyze(parsed, tenant)
        except TimeoutError:
            raise ApiError(504, "deadline_exceeded") from None
        self.metrics.tokenize_seconds.observe(time.perf_counter() - started)

        request_id = uuid.uuid4().hex
        result = self.runtime.submit(
            SchedRequest(
                request_id=request_id,
                tenant_id=tenant.tenant_id,
                arrival=arrival,
                deadline=arrival + slo.deadline,
                model_config_id=self.cfg.model.config_id,
                tokens=tokens,
                output_cap=parsed.output_cap,
                predicted_output=self.lengths.predict(slo.name, len(tokens), parsed.output_cap),
                prefix_keys=keys,
                slo=slo,
                trust_group=tenant.trust_group,
                sampling=parsed.sampling(),
                size_bytes=len(raw),
            )
        )
        if isinstance(result, Rejection):
            self.metrics.rejections.labels(result.reason).inc()
            raise ApiError(result.http_status, result.reason)
        usage = parsed.stream_options is not None and parsed.stream_options.include_usage
        return ChatStream(
            self.runtime, self.cfg.model.name, request_id, result, include_usage=usage, benchmark=benchmark
        )

    def _parse(self, raw: bytes, benchmark: bool) -> ChatRequest:
        try:
            parsed = ChatRequest.model_validate_json(raw)
        except ValidationError as e:
            issues = e.errors(include_input=False, include_url=False, include_context=False)
            where = "; ".join(f"{'.'.join(map(str, i['loc']))}: {i['msg']}" for i in issues[:5])
            raise ApiError(400, "invalid_request", where) from None
        if parsed.model != self.cfg.model.name:
            raise ApiError(404, "unknown_model")
        if parsed.ignore_eos and not benchmark:
            raise ApiError(400, "invalid_request", "ignore_eos: benchmark mode only")
        return parsed

    async def _analyze(
        self, parsed: ChatRequest, tenant: TenantConfig
    ) -> tuple[tuple[int, ...], tuple[bytes, ...]]:
        scope = self.scope(tenant.trust_group)
        messages = [{"role": x.role, "content": x.content} for x in parsed.messages]
        try:
            return await self.analyzer.analyze(messages, scope, self.cfg.model.context_limit)
        except AnalyzerBusy:
            raise ApiError(503, "tokenizer_overloaded") from None
        except ValueError:
            raise ApiError(400, "template_rejected_messages") from None


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())
