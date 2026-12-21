"""Random, reproducible table scenes for evaluation trials.

A scene = some of the eval objects at random (x, y, yaw), drawn from a seed, such that:
  - every pickable object is inside pick reach, the bowl inside place reach;
  - objects keep a gripper's width apart (the jaw needs room to swing);
  - the named location the task uses (if any) stays clear;
  - everything is in view of the wrist camera from the `scan` pose. That view is
    small: about x 0.14-0.32 m, y +-0.08 (near) to +-0.14 m (far), so 3-4 objects.
Same seed -> same scene, so any failed trial can be replayed exactly.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from ..arm.kinematics import Kinematics
from ..config import Config, SimObjectCfg
from ..perception.calibration import Intrinsics

# Labels use distinct colour words, so a description names exactly one object.
EVAL_OBJECTS: tuple[SimObjectCfg, ...] = (
    SimObjectCfg(label="red cup", shape="cylinder", size=[0.025, 0.04], pos=(0, 0),
                 rgba=(0.85, 0.12, 0.10, 1), mass=0.04),
    SimObjectCfg(label="green block", shape="box", size=[0.015, 0.015, 0.015], pos=(0, 0),
                 rgba=(0.15, 0.70, 0.20, 1), mass=0.02),
    SimObjectCfg(label="yellow block", shape="box", size=[0.0125, 0.02, 0.0125], pos=(0, 0),
                 rgba=(0.95, 0.80, 0.10, 1), mass=0.02),
    SimObjectCfg(label="purple can", shape="cylinder", size=[0.02, 0.045], pos=(0, 0),
                 rgba=(0.50, 0.20, 0.65, 1), mass=0.05),
    SimObjectCfg(label="blue bowl", shape="cylinder", size=[0.055, 0.02], pos=(0, 0),
                 rgba=(0.10, 0.30, 0.85, 1), mass=0.08),
)
TARGET = "blue bowl"
JAW_ROOM_M = 0.05          # extra gap between objects for the moving jaw
LOCATION_ROOM_M = 0.05     # keep this clear around named locations
MIN_PICK_R_M = 0.14        # closer than this the arm folds awkwardly over the object
MIN_PLACE_R_M = 0.16
MAX_PLACE_R_M = 0.30
AZIMUTH_DEG = 55           # objects within +-55 deg of straight ahead
VIEW_MARGIN = 0.08         # keep projections this fraction inside the image edges


@dataclass
class Scene:
    seed: int
    objects: list[SimObjectCfg]           # positioned copies

    def to_dict(self) -> dict:
        return {"seed": self.seed,
                "objects": [{"label": o.label, "x": round(o.pos[0], 3), "y": round(o.pos[1], 3),
                             "yaw_deg": round(o.yaw_deg, 1)} for o in self.objects]}

    def get(self, label: str) -> SimObjectCfg:
        return next(o for o in self.objects if o.label == label)


def footprint_r(o: SimObjectCfg) -> float:
    """Radius of the object's footprint on the table (any yaw)."""
    return o.size[0] if o.shape != "box" else math.hypot(o.size[0], o.size[1])


def in_view(cfg: Config, pts: list[tuple[float, float, float]]) -> bool:
    """All points project inside the wrist image (with a margin) from the scan pose."""
    q = cfg.named_poses["scan"]
    T = Kinematics(cfg.joints).camera_pose(q)            # OpenCV axes, base frame
    w, h = cfg.sim.render_width, cfg.sim.render_height
    f = (h / 2) / math.tan(math.radians(cfg.sim.camera_fovy_deg) / 2)
    intr = Intrinsics(fx=f, fy=f, cx=w / 2, cy=h / 2)
    for p in pts:
        pc = T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])
        if pc[2] <= 0.01:
            return False
        u, v = intr.fx * pc[0] / pc[2] + intr.cx, intr.fy * pc[1] / pc[2] + intr.cy
        if not (VIEW_MARGIN * w <= u <= (1 - VIEW_MARGIN) * w and VIEW_MARGIN * h <= v <= (1 - VIEW_MARGIN) * h):
            return False
    return True


def sample_scene(cfg: Config, seed: int, labels: list[str] | None = None, keep_clear: list[str] = (),
                 random_yaw: bool = True, place_targets: tuple[str, ...] = (TARGET,)) -> Scene:
    """`labels`: which eval objects to place (default all); `keep_clear`: named
    locations that must stay free; `place_targets`: objects only placed onto, never
    picked, so they may sit out to place reach instead of pick reach."""
    rng = random.Random(seed)
    pick_r = cfg.workspace.max_pick_radius_m
    objects = [o for o in EVAL_OBJECTS if labels is None or o.label in labels]
    locs = [tuple(cfg.locations[n]) for n in keep_clear]
    for _restart in range(200):          # greedy placement can paint itself into a corner: start over
        out = _place(cfg, rng, objects, locs, pick_r, random_yaw, max_tries=200, place_targets=place_targets)
        if out is not None:
            return Scene(seed, out)
    raise RuntimeError(f"seed {seed}: could not fit {[o.label for o in objects]} in view")


def _place(cfg, rng, objects, locs, pick_r, random_yaw, max_tries, place_targets=(TARGET,)):
    placed: list[tuple[float, float, float]] = []       # (x, y, footprint radius)
    out = []
    # the big bowl first: it is the hardest to fit
    for o in sorted(objects, key=lambda o: -footprint_r(o)):
        lo, hi = (MIN_PLACE_R_M, MAX_PLACE_R_M) if o.label in place_targets else (MIN_PICK_R_M, pick_r)
        fr = footprint_r(o)
        for _ in range(max_tries):
            r = math.sqrt(rng.uniform(lo * lo, hi * hi))           # uniform over the area
            az = math.radians(rng.uniform(-AZIMUTH_DEG, AZIMUTH_DEG))
            x, y = r * math.cos(az), r * math.sin(az)
            if any(math.hypot(x - px, y - py) < fr + pr + JAW_ROOM_M for px, py, pr in placed):
                continue
            if any(math.hypot(x - lx, y - ly) < fr + LOCATION_ROOM_M for lx, ly in locs):
                continue
            if not in_view(cfg, [(x, y, 0.0), (x, y, 2 * o.half_height)]):
                continue
            break
        else:
            return None
        placed.append((x, y, fr))
        yaw = rng.uniform(0, 90) if (random_yaw and o.shape == "box") else 0.0
        out.append(o.model_copy(update={"pos": (x, y), "yaw_deg": yaw}))
    return out
