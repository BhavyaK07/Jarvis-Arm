"""Run evaluation trials in the MuJoCo sim.

Each trial: draw a task and a scene from the trial's seed, build a FRESH sim world
(so nothing leaks between trials), run the instruction through the real stack
(TaskRunner -> agent -> skills -> controller -> physics), then judge success from
the simulator's ground truth. One JSON line per trial, written as it finishes, so
a long run that gets interrupted keeps what it has.

Trial seeds are `base_seed + index`, so trial 17 of any run with the same base
seed is the same task in the same scene: replay it with `--only 17`.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from ..config import Config, load_config
from .scenes import TARGET, sample_scene
from .tasks import Task, held_now, judge, sample_task

log = logging.getLogger(__name__)

TRIAL_TIMEOUT_S = 240          # a task still running after this is cancelled and fails
GOT_IT_DELAY_S = 0.5


def _states(world) -> dict:
    return {o["label"]: {"pos": o["pos"].tolist(), "R": o["R"].tolist()} for o in world.object_states()}


def build_trial(base: Config, index: int, base_seed: int, fingers: str, kinds=None) -> tuple[Task, object, Config]:
    seed = base_seed + index
    task = sample_task(seed, kinds)
    keep = [task.location] if task.location else []
    far = (TARGET, task.onto) if task.onto else (TARGET,)      # only placed onto: may sit out to place reach
    scene = sample_scene(base, seed, task.labels, keep_clear=keep, place_targets=far)
    cfg = base.model_copy(deep=True)
    cfg.mode = "sim"
    cfg.gripper.fingers = fingers
    cfg.sim.objects = scene.objects
    return task, scene, cfg


def run_trial(index: int, base_seed: int = 0, fingers: str = "stock", agent: str = "scripted",
              out_dir: str = "logs/eval", kinds=None, config_path: str | None = None,
              viewer: bool = False) -> dict:
    """One trial, start to finish. Never raises: errors become a failed record."""
    from ..arm.controller import ArmController
    from ..drivers.sim import SimCamera, SimGrounder, SimServoBus, SimToF, SimWorld
    from ..executive.task_runner import TaskRunner
    from ..skills import SkillContext, build_registry
    from ..world.scene import Scene as SceneMemory

    base = load_config(config_path) if config_path else load_config()
    task, scene, cfg = build_trial(base, index, base_seed, fingers, kinds)
    cfg.logging.dir = str(Path(out_dir) / "logs")
    rec = {"trial": index, "seed": base_seed + index, "fingers": fingers, "agent": agent,
           "task": task.to_dict(), "scene": scene.to_dict()}
    t0 = time.monotonic()
    world = ctl = cam = None
    try:
        world = SimWorld(cfg)
        bus = SimServoBus(world, cfg)
        cam = SimCamera(world)
        if viewer:
            world.launch_viewer()
        world.start()
        ctl = ArmController(bus, cfg)
        ctl.start()
        cam.start()
        memory = SceneMemory()
        ctx = SkillContext(cfg=cfg, controller=ctl, camera=cam, tof=SimToF(world),
                           grounder=SimGrounder(world), scene=memory, say=lambda t: None,
                           ask_user=lambda *a, **k: None, pixel_to_table=world.pixel_to_table)
        runner = TaskRunner(_agent(cfg, agent, memory, cam), build_registry(), ctx, cfg.agent,
                            cfg.logging.dir, answer_timeout_s=5.0)
        time.sleep(0.5)                                   # let objects settle on the table
        before = _states(world)

        # The "user": says "got it" when offered the object; otherwise stays quiet.
        handover: dict | None = None
        done = threading.Event()

        def user():
            nonlocal handover
            while not done.is_set():
                if runner.awaiting_answer:
                    if task.kind == "give":
                        grasp, _ = ctl.tool_pose("grasp")
                        snap = _states(world)
                        handover = {"held": held_now(task, cfg, snap, grasp),
                                    "obj_pos": [round(v, 3) for v in snap[task.obj]["pos"]]}
                        time.sleep(GOT_IT_DELAY_S)
                        runner.provide_answer("got it")
                    while runner.awaiting_answer and not done.is_set():
                        time.sleep(0.05)
                time.sleep(0.05)
        threading.Thread(target=user, daemon=True).start()

        result: dict = {}
        th = threading.Thread(target=lambda: result.setdefault("r", runner.run_sync(task.instruction)), daemon=True)
        th.start()
        th.join(TRIAL_TIMEOUT_S)
        if th.is_alive():
            runner.cancel("eval timeout")
            th.join(20)
        done.set()
        res = result.get("r")
        time.sleep(1.0)                                   # let anything that was dropped come to rest
        after = _states(world)
        grasp, _ = ctl.tool_pose("grasp")
        truth = judge(task, cfg, before, after, grasp, ctl.joint_positions()["gripper"], handover)
        steps = res.steps if res else []
        first_fail = next((s for s in steps if not s.result.get("ok")), None)
        rec.update({
            "claimed_ok": bool(res and res.ok), "summary": res.summary if res else "timed out",
            "ok": bool(truth.ok), "truth": truth.reason, "disturbed": truth.disturbed,
            "halted": bool(ctl.halted), "halt_reason": getattr(ctl, "halt_reason", None) if ctl.halted else None,
            "handover": handover,
            "skill_calls": len(steps),
            "steps": [{"skill": s.skill, "ok": s.result.get("ok"), "msg": s.result.get("message", "")[:160]}
                      for s in steps],
            "first_fail": ({"skill": first_fail.skill, "msg": first_fail.result.get("message", "")[:160]}
                           if first_fail else None),
            "final": {k: [round(v, 3) for v in s["pos"]] for k, s in after.items()},
        })
    except Exception as e:  # noqa: BLE001 - a broken trial is data too
        rec.update({"ok": False, "claimed_ok": False, "truth": f"harness error: {type(e).__name__}: {e}",
                    "error": traceback.format_exc(limit=5), "skill_calls": 0, "steps": [], "halted": False})
    finally:
        rec["duration_s"] = round(time.monotonic() - t0, 1)
        for stop in ((lambda: ctl.shutdown()) if ctl else None, (lambda: cam.stop()) if cam else None,
                     (lambda: world.stop()) if world else None):
            if stop:
                try:
                    stop()
                except Exception:  # noqa: BLE001
                    pass
    return rec


def _agent(cfg: Config, choice: str, memory, camera):
    from ..brain.agent import ScriptedAgent
    if choice == "scripted":
        return ScriptedAgent(list(cfg.locations))
    from ..main import build_agent
    return build_agent(cfg, "gemini", offline=False, api_key=os.getenv("GEMINI_API_KEY"),
                       scene=memory, camera=camera)


def run_trials(n: int, *, base_seed: int = 0, fingers: str = "stock", agent: str = "scripted",
               workers: int = 1, out: str | None = None, only: list[int] | None = None, kinds=None,
               config_path: str | None = None, viewer: bool = False,
               progress=lambda m: print(m, flush=True)) -> Path:
    """Run trials and append one JSON line each to `out`. Returns the file path."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(out or f"logs/eval/{stamp}-{fingers}-{agent}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = only if only is not None else list(range(n))
    kw = dict(base_seed=base_seed, fingers=fingers, agent=agent, out_dir=str(path.parent), kinds=kinds,
              config_path=config_path, viewer=viewer)
    passed = 0

    def record(rec: dict, k: int) -> None:
        nonlocal passed
        passed += rec["ok"]
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        mark = "PASS" if rec["ok"] else ("FAIL*" if rec.get("claimed_ok") else "FAIL")
        progress(f"[{k}/{len(indices)}] trial {rec['trial']:3d} {mark:5s} {rec['task']['instruction'] if 'task' in rec else ''}"
                 f" -> {rec.get('truth', '')} ({rec['duration_s']} s)   {passed}/{k} passed")

    if workers <= 1:
        for k, i in enumerate(indices, 1):
            record(run_trial(i, **kw), k)
    else:
        # MuJoCo + rendering per process; "spawn" keeps each worker's GL context clean
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(run_trial, i, **kw) for i in indices]
            for k, fut in enumerate(as_completed(futs), 1):
                record(fut.result(), k)
    progress(f"results: {path}   (FAIL* = the robot claimed success)")
    return path
