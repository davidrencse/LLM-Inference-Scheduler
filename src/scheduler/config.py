from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSection(_Strict):
    name: str
    revision: str
    config_id: str
    tokenizer: str
    engine_version: str = "0.33.0"
    context_limit: int = Field(default=4096, gt=1)
    block_size: int = Field(default=16, gt=0)


class SLOSection(_Strict):
    ttft: float = Field(gt=0)
    tpot: float = Field(gt=0)
    deadline: float = Field(gt=0, le=3600)


class TenantSection(_Strict):
    id: str
    key_env: str | None = None
    key_sha256: str | None = None
    weight: float = Field(default=1.0, gt=0)
    trust_group: str | None = None
    slo_class: str = "interactive"
    allowed_classes: list[str] = []
    max_queued: int = Field(default=256, gt=0)
    max_queued_tokens: int = Field(default=2_000_000, gt=0)
    max_outstanding: int = Field(default=256, gt=0)
    requests_per_second: float | None = Field(default=None, gt=0)
    tokens_per_second: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_key(self) -> TenantSection:
        if (self.key_env is None) == (self.key_sha256 is None):
            raise ValueError(f"tenant {self.id}: set exactly one of key_env and key_sha256")
        return self

    def key_digest(self) -> str:
        return self.key_sha256 or hashlib.sha256(secret(self.key_env).encode()).hexdigest()


class ReplicaSection(_Strict):
    id: str
    url: str
    shim: bool = True
    command: list[str] | None = None
    env: dict[str, str] = {}
    kv_capacity_tokens: int | None = None
    prompt_token_details: bool = True
    events_endpoint: str | None = None
    replay_endpoint: str | None = None


class PolicySection(_Strict):
    name: str = "hybrid"
    params: dict[str, Any] = {}


class PredictionSection(_Strict):
    profile: Path | None = None
    lengths: Path | None = None
    cold_start_output: float = Field(default=256.0, gt=0)
    online: bool = False


class CacheSection(_Strict):
    enabled: bool = True
    ttl: float = Field(default=300.0, gt=0)
    max_blocks: int = Field(default=50_000, gt=0)


class ServerSection(_Strict):
    max_body_bytes: int = Field(default=1_000_000, gt=0)
    tokenizer_threads: int = Field(default=2, gt=0)
    tokenizer_backlog: int = Field(default=64, gt=0)
    trace_path: Path | None = None
    trace_sample: float = Field(default=1.0, ge=0, le=1)


class Config(_Strict):
    model: ModelSection
    slo_classes: dict[str, SLOSection]
    tenants: list[TenantSection] = Field(min_length=1)
    replicas: list[ReplicaSection] = Field(min_length=1)
    policy: PolicySection = PolicySection()
    prediction: PredictionSection = PredictionSection()
    cache: CacheSection = CacheSection()
    server: ServerSection = ServerSection()
    scheduler: dict[str, Any] = {}
    runtime: dict[str, Any] = {}
    prefix_secret_env: str = "SCHED_PREFIX_SECRET"
    shim_token_env: str = "SCHED_SHIM_TOKEN"
    engine_key_env: str | None = None
    benchmark_token_env: str | None = None
    admin_token_env: str | None = None
    metrics_token_env: str | None = None

    @model_validator(mode="after")
    def _references(self) -> Config:
        for t in self.tenants:
            for name in (t.slo_class, *t.allowed_classes):
                if name not in self.slo_classes:
                    raise ValueError(f"tenant {t.id}: unknown SLO class {name}")
        for kind, ids in (
            ("tenant", [t.id for t in self.tenants]),
            ("replica", [r.id for r in self.replicas]),
        ):
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate {kind} id")
        return self


def secret(env: str | None) -> str:
    value = os.environ.get(env or "")
    if not value:
        raise RuntimeError(f"required secret environment variable {env} is not set")
    return value


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
