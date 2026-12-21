"""Evaluation harness.

    python -m jarvis_arm.eval run --trials 50 --fingers finray --workers 4
    python -m jarvis_arm.eval run --only 17 --viewer          # replay one trial, watch it (mjpython)
    python -m jarvis_arm.eval report logs/eval/<run>.jsonl
    python -m jarvis_arm.eval report --tasks logs/tasks.jsonl

Default agent is the offline scripted planner (free, deterministic plans). With
--agent gemini each trial costs ~3-5 cents (50 trials ~ $2).
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m jarvis_arm.eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run trials in the sim")
    r.add_argument("--trials", type=int, default=50)
    r.add_argument("--seed", type=int, default=0, help="base seed: trial i uses seed+i")
    r.add_argument("--fingers", choices=["stock", "finray"], default=None, help="default: config")
    r.add_argument("--agent", choices=["scripted", "gemini"], default="scripted")
    r.add_argument("--workers", type=int, default=1, help="parallel sim processes")
    r.add_argument("--only", type=int, nargs="+", help="run just these trial indices")
    r.add_argument("--kinds", nargs="+", choices=["place_in", "place_at", "give", "pick", "stack"])
    r.add_argument("--out", help="results .jsonl (default logs/eval/<time>-<fingers>-<agent>.jsonl)")
    r.add_argument("--config")
    r.add_argument("--viewer", action="store_true", help="watch in the MuJoCo viewer (macOS: mjpython, 1 worker)")
    p = sub.add_parser("report", help="summarise results")
    p.add_argument("path", nargs="?")
    p.add_argument("--tasks", help="summarise a live tasks.jsonl instead")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        from dotenv import load_dotenv
        from ..config import load_config
        from .harness import run_trials
        from .report import load, render, summarise
        load_dotenv(".env")
        fingers = a.fingers or (load_config(a.config) if a.config else load_config()).gripper.fingers
        path = run_trials(a.trials, base_seed=a.seed, fingers=fingers, agent=a.agent, workers=a.workers,
                          out=a.out, only=a.only, kinds=tuple(a.kinds) if a.kinds else None,
                          config_path=a.config, viewer=a.viewer)
        print()
        print(render(summarise(load(path)), f"{fingers} fingers, {a.agent} agent"))
        return 0

    from .report import load, render, summarise, summarise_task_log
    if a.tasks:
        print(summarise_task_log(a.tasks))
        return 0
    if not a.path:
        ap.error("report needs a results file or --tasks")
    s = summarise(load(a.path))
    print(json.dumps(s, indent=2) if a.json else render(s, a.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
