from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import yaml

from scheduler.config import Config, secret
from scheduler.core.types import SLOClass
from workloads.generators import ClassMix, WorkloadSpec, generate

from .live import LiveTarget, replay
from .metrics import Window, gain_ceiling, paired_interval, relative_gain, summarize


async def _reset_engines(cfg: Config) -> None:
    headers = {"x-sched-token": secret(cfg.shim_token_env)}
    async with httpx.AsyncClient(headers=headers, timeout=10) as client:
        for replica in cfg.replicas:
            for _ in range(50):
                r = await client.post(f"{replica.url}/_sched/reset_cache")
                if r.status_code == 200 and r.json()["reset"]:
                    break
                await asyncio.sleep(0.1)
            else:
                raise RuntimeError(f"{replica.id}: the prefix cache could not be reset to a cold state")


async def _ready(client: httpx.AsyncClient, replicas: int, process: subprocess.Popen[bytes]) -> None:
    async with asyncio.timeout(120):
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"the gateway exited with status {process.returncode}")
            try:
                if (await client.get("/readyz")).json()["ready_replicas"] == replicas:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.1)


async def _measure(
    gateway: Mapping[str, Any], raw: Mapping[str, Any], spec: WorkloadSpec, rate: float, seed: int, path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = Config.model_validate(gateway)
    path.write_text(yaml.safe_dump(dict(gateway)), encoding="utf-8")
    slos = {n: SLOClass(n, s.ttft, s.tpot, s.deadline) for n, s in cfg.slo_classes.items()}
    port = int(raw.get("port", 8090))
    url = f"http://127.0.0.1:{port}"
    process = await asyncio.to_thread(
        subprocess.Popen,
        [sys.executable, "-m", "scheduler", str(path), "--port", str(port)],
        stdout=subprocess.DEVNULL,
    )
    try:
        async with httpx.AsyncClient(base_url=url, timeout=5) as control:
            await _ready(control, len(cfg.replicas), process)
            await _reset_engines(cfg)
            warmup, window = float(raw["warmup"]), float(raw["window"])
            trace = generate(spec, rate, warmup + window, seed)
            target = LiveTarget(
                url,
                cfg.model.name,
                {t.id: secret(t.key_env) for t in cfg.tenants},
                secret(cfg.benchmark_token_env),
                fixed_length=bool(raw.get("fixed_length", False)),
            )
            results = await replay(target, trace, seed=seed)
            metrics = (await control.get("/metrics")).text
        summary = summarize(results, slos, Window(warmup, window))
        summary["valid"] = (summary["send_lag_p99"] or 0.0) <= float(raw.get("max_send_lag", 0.05))
        summary["unreleased_leases"] = sum(
            float(line.split()[-1])
            for line in metrics.splitlines()
            if line.startswith("sched_outstanding_leases{")
        )
        return summary, [asdict(r) for r in results]
    finally:
        process.terminate()
        await asyncio.to_thread(process.wait, 15)


async def run_live(raw: dict[str, Any], base: Path, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    w = dict(raw["workload"])
    spec = WorkloadSpec(
        classes=tuple(ClassMix(**c) for c in w.pop("classes")),
        tenants=tuple((t, float(s)) for t, s in w.pop("tenants").items()),
        **w,
    )
    jobs = [(name, rate, seed) for name in raw["policies"] for rate in raw["rates"] for seed in raw["seeds"]]
    random.Random(int(raw.get("order_seed", 0))).shuffle(jobs)
    runs: dict[tuple[str, float, int], dict[str, Any]] = {}
    for name, rate, seed in jobs:
        gateway = dict(raw["gateway"]) | {"policy": raw["policies"][name]}
        gateway["server"] = {
            **gateway.get("server", {}),
            "trace_path": str(out / f"trace-{name}-{rate}-{seed}.jsonl"),
        }
        for key in ("profile", "lengths"):
            value = gateway.get("prediction", {}).get(key)
            if value:
                gateway["prediction"] = {**gateway["prediction"], key: str((base / value).resolve())}
        for attempt in range(int(raw.get("max_repeats", 2)) + 1):
            summary, results = await _measure(gateway, raw, spec, rate, seed, out / f"gateway-{name}.yaml")
            summary["repeats"] = attempt
            if summary["valid"]:
                break
        runs[(name, rate, seed)] = summary
        (out / f"run-{name}-{rate}-{seed}.json").write_text(
            json.dumps({"summary": summary, "requests": results}), encoding="utf-8"
        )
    report: dict[str, Any] = {"hardware": raw["hardware"], "comparisons": [], "runs": []}
    for (name, rate, seed), s in sorted(runs.items()):
        report["runs"].append({"policy": name, "rate": rate, "seed": seed, **s})
    baseline, candidate = raw["baseline"], raw["candidate"]
    for rate in raw["rates"]:
        b = [runs[(baseline, rate, s)] for s in raw["seeds"]]
        c = [runs[(candidate, rate, s)] for s in raw["seeds"]]
        gb, gc = [x["goodput"] for x in b], [x["goodput"] for x in c]
        attainment = sum(x["attainment"] for x in b) / len(b)
        report["comparisons"].append(
            {
                "rate": rate,
                "baseline": baseline,
                "candidate": candidate,
                "baseline_attainment": attainment,
                "gain_ceiling": gain_ceiling(attainment),
                "relative_gain": relative_gain(sum(gb), sum(gc)),
                "absolute_gain": paired_interval(gb, gc),
            }
        )
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return {"hardware": report["hardware"], "comparisons": report["comparisons"]}
