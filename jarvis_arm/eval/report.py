"""Summarise evaluation trials (and, optionally, the live task log).

    python -m jarvis_arm.eval report logs/eval/<run>.jsonl [--json]
    python -m jarvis_arm.eval report --tasks logs/tasks.jsonl      # real-use log

Numbers that matter, in order:
  success rate + 95% interval   50 trials can't tell 80% from 88%; the interval says so
  false successes               the robot said "done" but it wasn't: worst kind of failure
  where it fails                first failing skill + its message, grouped
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials (sane at 0/n and n/n)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path: str | Path) -> list[dict]:
    recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for r in recs:                       # early runs wrote numpy bools as "True"/"False"
        for k in ("ok", "claimed_ok", "halted"):
            if isinstance(r.get(k), str):
                r[k] = r[k] == "True"
    return recs


def normalize(msg: str) -> str:
    """Group messages that differ only in numbers / ids."""
    msg = re.sub(r"obj\d+", "objN", msg)
    msg = re.sub(r"\(\s*-?[\d.]+\s*,\s*-?[\d.]+(\s*,\s*-?[\d.]+)?\s*\)", "(x, y)", msg)
    msg = re.sub(r"-?\d+(\.\d+)?", "#", msg)
    return msg[:110]


def _target_r(rec: dict) -> float | None:
    obj = rec.get("task", {}).get("obj")
    for o in rec.get("scene", {}).get("objects", []):
        if o["label"] == obj:
            return math.hypot(o["x"], o["y"])
    return None


def _bucket_r(r: float | None) -> str:
    if r is None:
        return "?"
    return "<18 cm" if r < 0.18 else "18-22 cm" if r < 0.22 else ">=22 cm"


def _yaw_bucket(rec: dict) -> str | None:
    obj = rec.get("task", {}).get("obj")
    if "block" not in (obj or ""):
        return None
    yaw = next((o["yaw_deg"] for o in rec["scene"]["objects"] if o["label"] == obj), 0.0) % 90
    return "square-on (<15 deg)" if min(yaw, 90 - yaw) < 15 else "diagonal"


def summarise(recs: list[dict]) -> dict:
    n = len(recs)
    k = sum(r["ok"] for r in recs)
    lo, hi = wilson(k, n)
    groups: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        t = r.get("task", {})
        groups["task"][t.get("kind", "?")].append(r["ok"])
        groups["object"][t.get("obj", "?")].append(r["ok"])
        groups["distance"][_bucket_r(_target_r(r))].append(r["ok"])
        if (yb := _yaw_bucket(r)) is not None:
            groups["block yaw"][yb].append(r["ok"])
    fails = Counter()
    for r in recs:
        if not r["ok"]:
            ff = r.get("first_fail")
            fails[f"{ff['skill']}: {normalize(ff['msg'])}" if ff else f"(no failing skill) {normalize(r.get('truth', ''))}"] += 1
    durations = sorted(r.get("duration_s", 0) for r in recs)
    return {
        "trials": n, "passed": k, "rate": k / n if n else 0.0, "ci95": [lo, hi],
        "false_success": sum(r.get("claimed_ok") and not r["ok"] for r in recs),
        "false_failure": sum(r["ok"] and not r.get("claimed_ok") for r in recs),
        "halts": sum(bool(r.get("halted")) for r in recs),
        "disturbed": sum(bool(r.get("disturbed")) for r in recs),
        "harness_errors": sum("error" in r for r in recs),
        "median_s": durations[n // 2] if n else 0, "mean_skill_calls": sum(r.get("skill_calls", 0) for r in recs) / max(n, 1),
        "groups": {g: {key: [sum(v), len(v)] for key, v in sorted(d.items())} for g, d in groups.items()},
        "failures": fails.most_common(),
        "false_success_trials": [r["trial"] for r in recs if r.get("claimed_ok") and not r["ok"]],
        "failed_trials": [r["trial"] for r in recs if not r["ok"]],
    }


def render(s: dict, title: str = "") -> str:
    pct = lambda k, n: f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"   # noqa: E731
    out = [f"## {title}" if title else "## Evaluation",
           f"**Success: {pct(s['passed'], s['trials'])}**, 95% interval "
           f"{100 * s['ci95'][0]:.0f}-{100 * s['ci95'][1]:.0f}%",
           f"False successes (said done, wasn't): {s['false_success']}"
           + (f"  trials {s['false_success_trials']}" if s['false_success_trials'] else ""),
           f"False failures (said failed, was fine): {s['false_failure']}",
           f"Arm halts: {s['halts']}   Disturbed other objects: {s['disturbed']}   "
           f"Harness errors: {s['harness_errors']}",
           f"Median trial {s['median_s']:.0f} s, {s['mean_skill_calls']:.1f} skill calls on average", ""]
    for g, d in s["groups"].items():
        out.append(f"| {g} | passed |")
        out.append("|---|---|")
        out += [f"| {key} | {pct(*v)} |" for key, v in d.items()]
        out.append("")
    if s["failures"]:
        out.append("| first failure | count |")
        out.append("|---|---|")
        out += [f"| {m} | {c} |" for m, c in s["failures"]]
        out.append("")
    if s["failed_trials"]:
        out.append(f"Failed trials (replay with --only): {s['failed_trials']}")
    return "\n".join(out)


def summarise_task_log(path: str | Path) -> str:
    """Per-task and per-skill success from the live tasks.jsonl (what the robot
    reports about itself: no ground truth there)."""
    recs = load(path)
    calls: dict[str, list[bool]] = defaultdict(list)
    for r in recs:
        for s in r.get("steps", []):
            calls[s["skill"]].append(bool(s["result"].get("ok")))
    k = sum(r["ok"] for r in recs)
    lo, hi = wilson(k, len(recs))
    out = [f"## Task log {path}", f"Tasks reported OK: {k}/{len(recs)} (95% {100 * lo:.0f}-{100 * hi:.0f}%)", "",
           "| skill | ok / calls |", "|---|---|"]
    out += [f"| {sk} | {sum(v)}/{len(v)} |" for sk, v in sorted(calls.items())]
    return "\n".join(out)
