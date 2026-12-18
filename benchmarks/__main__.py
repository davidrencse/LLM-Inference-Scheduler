from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from .experiment import Experiment
from .fitting import fit_from_traces
from .live_experiment import run_live
from .plan import load_plan
from .report import write_report


def main() -> None:
    p = argparse.ArgumentParser(prog="benchmarks")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sim", help="full synthetic protocol: train, validate, test, ablate")
    s.add_argument("config", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int)
    f = sub.add_parser("fit", help="fit latency and length profiles from gateway traces")
    f.add_argument("--train", type=Path, nargs="+", required=True)
    f.add_argument("--holdout", type=Path, nargs="+", required=True)
    f.add_argument("--batch-knee", type=float, required=True)
    f.add_argument("--config-id", required=True)
    f.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("live", help="open-loop comparison of gateway configurations on real engines")
    v.add_argument("config", type=Path)
    v.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "sim":
        report = Experiment(load_plan(a.config), a.workers).run()
        write_report(report, a.out)
        print((a.out / "summary.txt").read_text(encoding="utf-8"))
    elif a.command == "fit":

        def rows(paths: list[Path]) -> list[dict[str, object]]:
            return [json.loads(x) for path in paths for x in path.read_text(encoding="utf-8").splitlines()]

        profile, lengths, censoring = fit_from_traces(
            rows(a.train),
            rows(a.holdout),
            batch_knee=a.batch_knee,
            source="measured",
            config_id=a.config_id,
        )
        profile.save(a.out / "profile.json")
        lengths.save(a.out / "lengths.json")
        print(json.dumps({"profile": asdict(profile), "censoring": censoring}, indent=2))
    else:
        raw = yaml.safe_load(a.config.read_text(encoding="utf-8"))
        print(json.dumps(asyncio.run(run_live(raw, a.config.parent, a.out)), indent=2))


if __name__ == "__main__":
    main()
