"""Evaluation tasks and their ground-truth success checks.

A trial's task is drawn from its seed (kind, object, instruction), then the scene
is built around it. Success is judged from the SIMULATOR's state, never from what
the robot says, so "the robot claimed success but the cup is on the floor" shows
up as a false success instead of a pass.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from .scenes import EVAL_OBJECTS, TARGET

PICKABLE = [o.label for o in EVAL_OBJECTS if o.label != TARGET]
HALF_H = {o.label: o.half_height for o in EVAL_OBJECTS}
SHAPE = {o.label: o.shape for o in EVAL_OBJECTS}
BOWL_R = next(o.size[0] for o in EVAL_OBJECTS if o.label == TARGET)
BOWL_TOP = 2 * HALF_H[TARGET]

# (kind, weight). place_in = the main "put X in the bowl" skill chain.
# Weight 0 = only when asked for (--kinds stack): keeps the default 50-trial mix,
# and so every earlier run's seeds, unchanged.
KINDS = (("place_in", 0.40), ("place_at", 0.20), ("give", 0.25), ("pick", 0.15), ("stack", 0.0))
# stack: a block onto something with a flat top it can sit on
STACK_OBJS = ("green block", "yellow block")
STACK_ONTO = ("red cup", "purple can", "green block")
LOCATIONS = ("center", "left", "right")

IN_BOWL_MARGIN_M = 0.01      # centre must be this far inside the bowl's rim
AT_LOCATION_TOL_M = 0.04     # "on the left" = within 4 cm of the named spot
LIFTED_M = 0.03              # held: bottom this far above the table
NEAR_GRIPPER_M = 0.06        # held: centre this close to the grasp point
DISTURB_M = 0.02             # another object moved more than this


@dataclass
class Task:
    kind: str
    obj: str
    instruction: str
    location: str | None = None
    distractors: list[str] = field(default_factory=list)
    onto: str | None = None             # stack: the object to put it on

    @property
    def labels(self) -> list[str]:
        extra = [TARGET] if self.kind == "place_in" else [self.onto] if self.onto else []
        return [self.obj, *extra, *self.distractors]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "obj": self.obj, "location": self.location, "onto": self.onto,
                "instruction": self.instruction, "distractors": self.distractors}


def sample_task(seed: int, kinds: tuple[str, ...] | None = None) -> Task:
    rng = random.Random(f"task-{seed}")
    if kinds is None:
        options = [(k, w) for k, w in KINDS if w > 0]
    else:
        options = [(k, w or 0.2) for k, w in KINDS if k in kinds]
    kind = rng.choices([k for k, _ in options], [w for _, w in options])[0]
    if kind == "stack":
        obj = rng.choice(STACK_OBJS)
        onto = rng.choice([o for o in STACK_ONTO if o != obj])
        pool = [p for p in PICKABLE + [TARGET] if p not in (obj, onto)]
        return Task(kind, obj, f"put the {obj} on the {onto}", None,
                    rng.sample(pool, rng.choice((0, 1))), onto=onto)
    obj = rng.choice(PICKABLE)
    loc = rng.choice(LOCATIONS) if kind == "place_at" else None
    instruction = {"place_in": f"put the {obj} in the {TARGET}",
                   "place_at": f"put the {obj} on the {loc}",
                   "give": f"give me the {obj}",
                   "pick": f"pick up the {obj}"}[kind]
    # 1-2 distractors; the bowl is often one of them even when it isn't the target
    pool = [p for p in PICKABLE if p != obj] + ([TARGET] if kind != "place_in" else [])
    distractors = rng.sample(pool, rng.choice((1, 2)))
    return Task(kind, obj, instruction, loc, distractors)


@dataclass
class Truth:
    ok: bool
    reason: str
    disturbed: list[str]


def _upright(R) -> bool:
    return float(np.asarray(R)[2, 2]) > 0.9


def judge(task: Task, cfg: Config, before: dict, after: dict, grasp_pos, gripper_deg: float,
          handover: dict | None) -> Truth:
    """before/after: {label: {"pos": xyz, "R": 3x3}} from SimWorld.object_states().
    grasp_pos: grasp point (world) at the end. handover: snapshot taken when the
    robot asked the user to take the object (None if it never asked)."""
    o = after[task.obj]
    p, hh = np.asarray(o["pos"]), HALF_H[task.obj]
    table = cfg.workspace.table_z_m
    disturbed = [lab for lab in after if lab != task.obj and
                 (math.dist(after[lab]["pos"][:2], before[lab]["pos"][:2]) > DISTURB_M or
                  (SHAPE[lab] == "cylinder" and not _upright(after[lab]["R"])))]
    upright = SHAPE[task.obj] != "cylinder" or _upright(o["R"])

    if task.kind == "place_in":
        b = np.asarray(after[TARGET]["pos"])
        d = math.dist(p[:2], b[:2])
        if d > BOWL_R - IN_BOWL_MARGIN_M:
            return Truth(False, f"not in the bowl ({d * 100:.1f} cm from its centre)", disturbed)
        if not upright:
            return Truth(False, "in the bowl but tipped over", disturbed)
        if p[2] - hh < table + BOWL_TOP - 0.01:
            return Truth(False, "under or beside the bowl, not in it", disturbed)
        return Truth(True, "in the bowl", disturbed)

    if task.kind == "stack":
        t = after[task.onto]
        tp, c = np.asarray(t["pos"]), next(o for o in EVAL_OBJECTS if o.label == task.onto)
        top_r = c.size[0] if c.shape == "cylinder" else min(c.size[0], c.size[1])
        d = math.dist(p[:2], tp[:2])
        if abs(p[2] - hh - (tp[2] + HALF_H[task.onto])) > 0.01:
            return Truth(False, f"not resting on the {task.onto} ({d * 100:.1f} cm off its centre, "
                                f"bottom at {(p[2] - hh - table) * 100:.1f} cm)", disturbed)
        if d > top_r:
            return Truth(False, f"on the {task.onto} but hanging over its edge ({d * 100:.1f} cm)", disturbed)
        if SHAPE[task.onto] == "cylinder" and not _upright(t["R"]):
            return Truth(False, f"the {task.onto} fell over", disturbed)
        return Truth(True, f"on the {task.onto}", disturbed)

    if task.kind == "place_at":
        loc = cfg.locations[task.location]
        d = math.dist(p[:2], loc)
        if d > AT_LOCATION_TOL_M:
            return Truth(False, f"{d * 100:.1f} cm from the {task.location} spot", disturbed)
        if not upright:
            return Truth(False, "at the spot but tipped over", disturbed)
        if abs(p[2] - hh - table) > 0.01:
            return Truth(False, "near the spot but not resting on the table", disturbed)
        return Truth(True, f"on the {task.location}", disturbed)

    if task.kind == "give":
        if handover is None:
            return Truth(False, "never offered it", disturbed)
        if not handover["held"]:
            return Truth(False, "offered an empty gripper", disturbed)
        if gripper_deg < 30:
            return Truth(False, "didn't let go after 'got it'", disturbed)
        return Truth(True, "handed over", disturbed)

    # pick
    held = bool(p[2] - hh > table + LIFTED_M and math.dist(p, grasp_pos) < NEAR_GRIPPER_M)
    return Truth(held, "holding it" if held else "not holding it at the end", disturbed)


def held_now(task: Task, cfg: Config, states: dict, grasp_pos) -> bool:
    p = np.asarray(states[task.obj]["pos"])
    return bool(p[2] - HALF_H[task.obj] > cfg.workspace.table_z_m + LIFTED_M
                and math.dist(p, grasp_pos) < NEAR_GRIPPER_M)
