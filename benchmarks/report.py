from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ADAPTIVE = "joint_feasibility"


def write_report(report: Mapping[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (directory / "summary.txt").write_text(render(report), encoding="utf-8")


def render(report: Mapping[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "    n/a" if x is None else f"{100 * x:6.1f}%"

    lines = [report["meta"]["evidence"], "", "FIXED LOAD: joint_feasibility against the strongest baseline"]
    lines.append(
        f"{'workload':<16}{'rate':>6}  {'baseline':<16}{'attain':>8}{'ceiling':>9}{'gain':>9}"
        f"  {'absolute gain, 95% interval':<30}{'target':<20}best observed (selected on test)"
    )
    for r in report["fixed_load"]:
        a = r["absolute_gain"]
        interval = f"{a['mean']:+.2f} [{a['low']:+.2f}, {a['high']:+.2f}] req/s"
        met = {True: "met", False: "MISSED", None: "n/a"}[r["target_met"]]
        kind = "gain>=10%" if r["stress_regime"] else "loss<=5%"
        lines.append(
            f"{r['workload']:<16}{r['rate']:>6}  {r['strongest_baseline']:<16}"
            f"{pct(r['baseline_attainment']):>8}{pct(r['gain_ceiling']):>9}{pct(r['relative_gain']):>9}"
            f"  {interval:<30}{met + ' (' + kind + ')':<20}"
            f"{r['best_observed_baseline']} {pct(r['gain_over_best_observed']).strip()}"
        )
    lines += ["", "ATTAINMENT BY POLICY"]
    names = list(report["fixed_load"][0]["policies"])
    lines.append(f"{'workload':<16}{'rate':>6}" + "".join(f"{n[:14]:>16}" for n in names))
    for r in report["fixed_load"]:
        cells = "".join(f"{pct(r['policies'][n]['attainment']):>16}" for n in names)
        lines.append(f"{r['workload']:<16}{r['rate']:>6}{cells}")
    lines += ["", "SUSTAINABLE CAPACITY (req/s; > means the grid was exhausted, * non-monotonic)"]
    lines.append(f"{'workload':<16}" + "".join(f"{n[:14]:>16}" for n in names))
    for w, row in report["capacity"].items():
        cells = ""
        for n in names:
            c = row[n]
            text = "none" if c["rate"] is None else f"{c['rate']}"
            text = (">" if c["censored"] == "all_pass" else "") + text + ("*" if c["non_monotonic"] else "")
            cells += f"{text:>16}"
        lines.append(f"{w:<16}{cells}")
    lines += ["", "ABLATIONS (goodput change against joint_feasibility)"]
    for w, ablations in report["ablations"].items():
        for name, a in ablations.items():
            d = a["versus_adaptive"]
            note = "  (changes shared controls)" if a["changes_shared_controls"] else ""
            lines.append(f"{w:<20}{name:<30}{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]{note}")
    lines += ["", "FAIRNESS among backlogged tenants"]
    for name, f in report["fairness"].items():
        lines.append(
            f"{name:<34} max share deviation {pct(f['max_deviation'])}   Jain {f['jain']:.4f}"
            f"   backlogged throughout: {f['continuously_backlogged']}"
        )
    lines += ["", "HELD-OUT PREDICTION ERROR"]
    lines += [f"{k:<20}{v:.4f}" for k, v in report["training"]["holdout_errors"].items()]
    return "\n".join(lines) + "\n"
