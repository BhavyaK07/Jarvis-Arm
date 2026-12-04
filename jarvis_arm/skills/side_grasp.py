"""Grasp upright cylinders (cans, cups, bottles) from the SIDE.

From above, the fins only reach the top ~4 cm of a can and pinch it near their
tips, so a tall can tips while the jaw closes or slides out when lifted (the
Fin-Ray "slipped out while lifting" failures). From the side the fins wrap the
can's middle, close to the palm, with the jaw closing horizontally across it.

The SO-101 can't hold the gripper level at can height: that needs ~130 deg at
the elbow or wrist (limits +-96/95). It CAN come in tilted 20-45 deg down,
about 20-29 cm from the base, which is still a side grasp: the closing axis is
horizontal and the can sits deep between the fins.

Everything is checked against gripper_model (the real shape of the housing,
camera, jaw and fins): the can's fit inside the open jaw, the jaw opening, and
every move's swept path against the table, the can and its neighbours. If no
side grasp passes, pick falls back to the top grasp.
"""
from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ..arm.gripper_model import PARTS, Clearance, GripperModel, Obstacle, clearance, joint_path
from ..arm.kinematics import ARM_JOINTS, GRASP_IN_GRIPPER, Unreachable, fk_frames
from .registry import SkillResult

if TYPE_CHECKING:
    from ..world.scene import SceneObject
    from . import SkillContext

log = logging.getLogger(__name__)

CYLINDER_WORDS = {"can", "cup", "mug", "bottle", "glass", "jar", "tin", "tube", "cylinder", "tumbler", "flask"}
SIDE_MIN_HEIGHT_M = 0.05      # shorter than this: a top grasp holds it fine
SIDE_PITCHES = (-20.0, -30.0, -40.0, -45.0, -50.0)    # shallowest (most from the side) first
SIDE_ROLLS = (90.0, -90.0)    # closing axis horizontal (checked); camera up preferred
SIDE_GRASP_FRACS = (0.45, 0.35)   # grip this far up the object (lower is easier to reach)
DROP_ABOVE_M = (0.02, 0.04)   # "drop" entry: start with the grip point this far above the object's top
SIDE_BACK_M = 0.07            # pre-grasp: this far back along the approach line
SIDE_LIFT_M = 0.06
SIDE_LIFT_CHECK_M = 0.02      # first part of the lift is guarded
FIN_GAP_M = 0.003             # ...and of the fixed finger
FIT_MAX_OFF_FIXED_M = 0.014   # object at most this far off the fixed finger's root face
JAW_MARGIN_M = 0.006          # open moving finger this far clear of the object
CLEAR_M = 0.008               # every other move: this far from everything
TABLE_CLEAR_M = 0.006
SELF_CLEAR_M = 0.005          # forearm this far from the shoulder bracket
NEIGHBOUR_DEFAULT_H_M = 0.10  # height assumed for a neighbour we haven't measured
NEIGHBOUR_DEFAULT_R_M = 0.04
RAISE_VIA_M = (0.04, 0.08, 0.12)   # if the direct move to the pre-grasp sweeps through something
SLOW_DPS = 30
JAM_SLACK_DEG = 8.0           # jaw stopped this far short of where it should meet the object: jammed
PLACE_ABOVE_M = 0.06          # come down onto the release point from this high
PLACE_RETREAT_M = 0.08        # after letting go, straight up this far (the object leaves through
                              # the jaw's open underside, the way it came in)
SURVEY_MAX_AGE_S = 30.0       # look at the whole table first unless that was done this recently
LINE_STEP_M = 0.01            # straight-line moves are executed as steps this long
GRASP_DEPTH_Z = GRASP_IN_GRIPPER[2]   # gripper z of the usual grasp point (19 mm in from the tips)


def might_side_grasp(label: str) -> bool:
    return bool(set(label.lower().replace("-", " ").split()) & CYLINDER_WORDS)


def looks_cylindrical(label: str, height: float | None, width: float | None) -> bool:
    """Upright cylinder tall enough to be worth a side grasp."""
    return might_side_grasp(label) and (height or 0.0) >= SIDE_MIN_HEIGHT_M


def survey_stale(ctx) -> bool:
    return time.monotonic() - getattr(ctx.scene, "full_scan_t", 0.0) > SURVEY_MAX_AGE_S


# ------------------------------------------------------------------ geometry
def _cyl_dist(P: np.ndarray, base: np.ndarray, axis: np.ndarray, length: float, r: float) -> np.ndarray:
    """Distance from points to a solid finite cylinder (negative inside)."""
    rel = P - base
    t = rel @ axis
    radial = np.linalg.norm(rel - np.outer(t, axis), axis=1) - r
    cap = np.maximum(-t, t - length)                    # >0 beyond an end cap
    outside = np.hypot(np.maximum(radial, 0), np.maximum(cap, 0))
    inside = np.maximum(radial, cap)
    return np.where((radial > 0) | (cap > 0), outside, inside)


def _gripper_points(model: GripperModel, jaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Gripper + jaw points in the gripper frame at this opening."""
    T = model.jaw_pose(jaw_deg)
    J = model.points["jaw"] @ T[:3, :3].T + T[:3, 3]
    return (np.vstack([model.points["gripper"], J]),
            np.concatenate([model.part_names["gripper"], model.part_names["jaw"]]))


@dataclass
class Fit:
    centre_g: np.ndarray      # object centre (at grip height) in the gripper frame
    opening: float            # jaw angle to approach with
    up_g: np.ndarray          # world vertical in the gripper frame
    contact_deg: float        # jaw angle at which the moving finger reaches the object


def _contact_deg(model: GripperModel, base, up_g, length, r, opening: float) -> float:
    """Closing from `opening`, the angle where the moving finger first touches."""
    for jaw in np.arange(opening, -10.0, -1.0):
        T = model.jaw_pose(jaw)
        J = model.points["jaw"] @ T[:3, :3].T + T[:3, 3]
        if _cyl_dist(J, base, up_g, length, r).min() <= 0.0:
            return float(jaw)
    return -10.0


def _fingers_inner_x(ctx) -> float:
    from .manipulation import FINGERS
    return FINGERS[ctx.cfg.gripper.fingers].fixed_inner_x


def fit_in_jaw(ctx: "SkillContext", model: GripperModel, R_world_gripper: np.ndarray, r: float,
               below: float, above: float) -> Fit | None:
    """Where an upright cylinder (radius r, `below` m under and `above` m over the
    grip point) sits inside the open jaw: as deep as possible (near the palm), just
    off the fixed finger, with the narrowest opening that clears it. Uses the real
    finger shapes: the fixed Fin-Ray fin leans 5 deg in, so its tip, not its root,
    is what the object would touch."""
    up_g = R_world_gripper.T @ np.array([0.0, 0.0, 1.0])
    g = ctx.cfg.gripper
    P_fixed = model.points["gripper"]                    # housing, palm, fixed finger, camera
    openings = list(range(int(g.closed_deg) + 20, int(g.open_deg) + 1, 5))
    deepest_out = GRASP_DEPTH_Z                          # never further out than the usual grasp point
    # gripper x of the centre, from the fixed finger outwards; never far from it
    # (pressed against the moving jaw, the closing finger only shoves it)
    x_max = _fingers_inner_x(ctx) + r + FIT_MAX_OFF_FIXED_M
    for cx in np.arange(-0.02, x_max + 1e-9, 0.002):
        for cz in np.arange(-0.03, deepest_out - 1e-9, -0.002):   # gripper z: from the palm outwards
            c = np.array([cx, 0.0, cz])
            base = c - up_g * below
            if _cyl_dist(P_fixed, base, up_g, below + above, r).min() < FIN_GAP_M:
                continue
            # clear of the fixed parts here: the narrowest opening that also clears it
            # (if none, the moving jaw's hinge is in the way: try a bit further out)
            for jaw in openings:
                T = model.jaw_pose(jaw)
                J = model.points["jaw"] @ T[:3, :3].T + T[:3, 3]
                if _cyl_dist(J, base, up_g, below + above, r).min() >= JAW_MARGIN_M:
                    return Fit(c, float(jaw), up_g,
                               _contact_deg(model, base, up_g, below + above, r, float(jaw)))
    return None


# ------------------------------------------------------------------ planning
@dataclass
class SidePlan:
    pitch: float
    roll: float
    fit: Fit
    q_pre: list[float]
    going_in: list[list[float]]       # q_pre -> grasp in short straight steps (last = the grasp)
    lift: list[list[float]]           # grasp -> lifted, straight up in short steps
    vias: list[list[float]]           # from the current pose to q_pre
    centre: np.ndarray                # object centre at grip height (world)
    approach: np.ndarray              # unit approach direction (world)
    entry: np.ndarray                 # unit direction from the grasp back out to the pre-grasp
    mode: str                         # "drop" or "slide"


def _obstacles(ctx: "SkillContext", obj: "SceneObject", table: float) -> list[Obstacle]:
    out = []
    for o in ctx.scene.all():
        if o.id == obj.id or o.status not in ("on_table", "placed"):
            continue
        r = o.width / 2 if o.width else NEIGHBOUR_DEFAULT_R_M
        h = o.height or o.est_height or NEIGHBOUR_DEFAULT_H_M
        out.append(Obstacle(o.x, o.y, r, table + h, o.label))
    return out


def with_held(model: GripperModel, centre_g, up_g, below: float, above: float, r: float) -> GripperModel:
    """The model plus a held upright cylinder (so it is checked against things too)."""
    centre_g, up_g = np.asarray(centre_g, float), np.asarray(up_g, float) / np.linalg.norm(up_g)
    u = np.cross(up_g, [1.0, 0, 0] if abs(up_g[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(up_g, u)
    n_ring = max(8, int(2 * math.pi * r / 0.006))
    ang = np.linspace(0, 2 * math.pi, n_ring, endpoint=False)
    ring = np.outer(np.cos(ang), u) * r + np.outer(np.sin(ang), v) * r
    pts = [centre_g + t * up_g + ring for t in np.arange(-below, above + 1e-9, 0.006)]
    for t in (-below, above):                                         # end caps
        for k in (0.33, 0.66):
            pts.append(centre_g + t * up_g + ring * k)
    P = np.vstack(pts)
    points = dict(model.points)
    names = dict(model.part_names)
    points["gripper"] = np.vstack([points["gripper"], P])
    names["gripper"] = np.concatenate([names["gripper"], np.full(len(P), "held object")])
    return GripperModel(points, model.T_jaw0, names, model.self_grid, model.self_axes, model.upper_arm)


def _kin_with(ctx: "SkillContext", tool_g: np.ndarray):
    kin = copy.copy(ctx.controller.kin)
    kin.tools = {**kin.tools, "side": tuple(float(v) for v in tool_g)}
    return kin


def _worst(model: GripperModel, path: Sequence[Sequence[float]], jaw: float, obstacles, table_z,
           parts=PARTS) -> Clearance:
    worst = Clearance(math.inf, "", "")
    for a, b in zip(path[:-1], path[1:]):
        for q in joint_path(a, b):
            gap = model.self_clearance(q) - SELF_CLEAR_M + CLEAR_M      # reported on the CLEAR_M scale
            if gap < worst.dist_m:
                worst = Clearance(gap, "forearm", "shoulder")
            pts, names = model.world_points(q, jaw, parts)
            c = clearance(pts, names, obstacles, table_z)
            if c.dist_m < worst.dist_m:
                worst = c
    return worst


def _raised(ctx, q: Sequence[float], up: float) -> list[float]:
    """The current pose moved straight up by `up` (same pitch and roll)."""
    from ..arm.kinematics import pitch_of
    f = fk_frames(q, ctx.controller.kin.tools)
    p, a = f["grasp"][:3, 3], -f["wrist_roll"][:3, 2]
    return list(ctx.controller.kin.ik(*(p + [0, 0, up]), pitch_of(a), q[4], seed_deg=q, tool="grasp").q_deg)


def _line(kin, a: np.ndarray, b: np.ndarray, pitch: float, roll: float, seed: Sequence[float]) -> list[list[float]]:
    """Joint poses every LINE_STEP_M along the straight line a -> b (b included):
    executed as short moves, the gripper really travels the line that was checked."""
    n = max(1, int(math.ceil(np.linalg.norm(b - a) / LINE_STEP_M)))
    out, q = [], list(seed)
    for t in np.linspace(0, 1, n + 1)[1:]:
        q = list(kin.ik(*(a + (b - a) * t), pitch, roll, seed_deg=q, tool="side").q_deg)
        out.append(q)
    return out


def plan(ctx: "SkillContext", obj: "SceneObject", x: float, y: float, top: float, width: float,
         q_now: Sequence[float]) -> tuple[SidePlan | None, str]:
    """Best side grasp, or (None, why not).

    Two ways in, both with the gripper already turned sideways:
      "drop":  come straight DOWN over the object - the jaw is open underneath
               too, so the object rises between the fingers. The pre-grasp is
               above the object, as far from the base as the grasp itself.
      "slide": slide in along the gripper axis, fingertips first. Needs a pre-grasp
               7 cm nearer the base, where the arm often can't tilt this shallow.
    """
    table = ctx.cfg.workspace.table_z_m
    h, r = top - table, width / 2
    model = GripperModel.load(ctx.cfg.gripper.fingers)
    target = Obstacle(x, y, r, top, obj.label)
    others = _obstacles(ctx, obj, table)
    reasons: list[str] = []
    for pitch in SIDE_PITCHES:
        for roll in SIDE_ROLLS:
            for frac in SIDE_GRASP_FRACS:
                z_c = table + frac * h
                found, why = _plan_one(ctx, model, obj, x, y, z_c, top, r, pitch, roll, q_now, target, others)
                if found is not None:
                    return found, ""
                reasons.append(why)
    # the most informative reason: anything past "can't reach"
    told = [w for w in reasons if not w.startswith("can't reach")]
    return None, (told or reasons or ["no side approach"])[0]


def _plan_one(ctx, model, obj, x, y, z_c, top, r, pitch, roll, q_now, target, others):
    table = ctx.cfg.workspace.table_z_m
    try:
        sol0 = ctx.controller.kin.ik(x, y, z_c, pitch, roll, seed_deg=q_now, tool="grasp")
    except Unreachable:
        return None, f"can't reach it from the side at pitch {pitch:.0f}"
    R = fk_frames(sol0.q_deg)["wrist_roll"][:3, :3]
    if abs(R[2, 0]) > 0.2:                   # closing axis not horizontal at this roll
        return None, "can't reach: closing axis not level"
    if R[2, 1] < -0.2:                       # camera hanging under the gripper
        return None, "can't reach: camera would be underneath"
    fit = fit_in_jaw(ctx, model, R, r, z_c - table, top - z_c)
    if fit is None:
        return None, f"the {obj.label} ({2 * r * 1000:.0f} mm) doesn't fit between the fingers from the side"
    kin = _kin_with(ctx, fit.centre_g)
    c = np.array([x, y, z_c])
    try:
        q_grasp = list(kin.ik(*c, pitch, roll, seed_deg=sol0.q_deg, tool="side").q_deg)
        lift = _line(kin, c, c + [0, 0, SIDE_LIFT_M], pitch, roll, q_grasp)
    except Unreachable:
        return None, f"can't reach the {obj.label}'s side at pitch {pitch:.0f}"
    a = -fk_frames(q_grasp)["wrist_roll"][:3, 2]
    # lifting it out: the object comes with us, so it's checked too (neighbours only)
    loaded = with_held(model, fit.centre_g, fit.up_g, z_c - table, top - z_c, r)
    c_up = _worst(loaded, [q_grasp, *lift], ctx.cfg.gripper.closed_deg, others, None)
    if c_up.dist_m < CLEAR_M:
        return None, f"lifting, the {c_up.part} would hit the {c_up.what}"
    why = f"can't reach a pre-grasp at pitch {pitch:.0f}"
    entries = [("drop", np.array([0.0, 0.0, 1.0]), [top - z_c + d for d in DROP_ABOVE_M]),
               ("slide", -a, [SIDE_BACK_M])]
    for mode, e, dists in entries:
        for dist in dists:
            pre = c + e * dist
            try:
                out = _line(kin, c, pre, pitch, roll, q_grasp)      # planned outwards from the grasp...
            except Unreachable:
                continue
            q_pre = out[-1]
            going_in = [*out[::-1], q_grasp]                       # ...travelled inwards
            # going in: fingers around the object without touching it, clear of the rest
            c_obj = _worst(model, going_in, fit.opening, [target], None)
            if c_obj.dist_m < FIN_GAP_M * 0.5:
                why = f"going in ({mode}), the {c_obj.part} would hit the {obj.label}"
                continue
            c_env = _worst(model, going_in, fit.opening, others, table)
            if c_env.dist_m < (TABLE_CLEAR_M if c_env.what == "table" else CLEAR_M):
                why = f"going in ({mode}), the {c_env.part} would hit the {c_env.what}"
                continue
            # getting to the pre-grasp: directly, or rise first, turn sideways up
            # there, and come down onto it (the turn sweeps the fingers a long way)
            for up in (0.0, *RAISE_VIA_M):
                path = [list(q_now)]
                if up:
                    try:
                        path.append(_raised(ctx, q_now, up))
                        path.append(list(kin.ik(*(pre + [0, 0, up]), pitch, roll, seed_deg=q_pre,
                                                tool="side").q_deg))
                    except Unreachable:
                        continue
                path.append(q_pre)
                cw = _worst(model, path, fit.opening, [target, *others], table)
                if cw.dist_m >= (TABLE_CLEAR_M if cw.what == "table" else CLEAR_M):
                    return SidePlan(pitch, roll, fit, q_pre, going_in[1:], lift, path[1:-1], c, a, e, mode), ""
                why = f"getting beside it, the {cw.part} would hit the {cw.what}"
    return None, why


# ------------------------------------------------------------------ execution
class _Line:
    """Adapter so manipulation._close_compliant can ease back along the approach."""
    def __init__(self, ctx, kin, p: SidePlan):
        self.ctx, self.kin, self.p = ctx, kin, p

    def back(self, dist: float) -> np.ndarray:
        return self.p.centre + self.p.entry * dist

    def move(self, point, slow: bool = False) -> str | None:
        return _move_to(self.ctx, self.kin, point, self.p, slow)


def _move_q(ctx: "SkillContext", q: Sequence[float], slow: bool = False, guard: bool = False) -> str | None:
    from .manipulation import GUARD
    r = ctx.controller.move_joints(dict(zip(ARM_JOINTS, q)), speed_dps=SLOW_DPS if slow else None,
                                   guard_load_pct=GUARD if guard else None, stall_guard=guard)
    return None if r.ok else r.reason


def _move_to(ctx, kin, point, p: SidePlan, slow=False, guard=False) -> str | None:
    q = ctx.controller.joint_positions()
    try:
        sol = kin.ik(*point, p.pitch, p.roll, seed_deg=[q[n] for n in ARM_JOINTS], tool="side")
    except Unreachable as e:
        return f"unreachable: {e}"
    return _move_q(ctx, sol.q_deg, slow, guard)


def pick(ctx: "SkillContext", obj: "SceneObject", x: float, y: float, top: float, width: float) -> SkillResult | None:
    """Side grasp of an upright cylinder; None if no side grasp is possible (the
    caller falls back to a top grasp). Starts from wherever the arm is (above the
    object after the ToF probe)."""
    from . import manipulation as m
    from .scan import _look
    from ..perception.grounding import ALL_OBJECTS

    # From the side the wrist comes in LOW on the base side of the object, where
    # the close-up camera can't see (it knocked over a cup 10 cm nearer the base
    # that only `find` had been told about). Know what's there first.
    if survey_stale(ctx):
        _, err = _look(ctx, ALL_OBJECTS)
        if err:
            log.info("%s: no side grasp (couldn't look around first: %s)", obj.label, err)
            return None
    q = ctx.controller.joint_positions()
    q_now = [q[n] for n in ARM_JOINTS]
    p, why = plan(ctx, obj, x, y, top, width, q_now)
    if p is None:
        log.info("%s: no side grasp (%s): grasping from above", obj.label, why)
        return None
    table = ctx.cfg.workspace.table_z_m
    g = ctx.cfg.gripper
    log.info("%s: side grasp at pitch %.0f roll %.0f, %.0f mm up, jaw %.0f deg, centre %s in the gripper",
             obj.label, p.pitch, p.roll, (p.centre[2] - table) * 1000, p.fit.opening,
             np.round(p.fit.centre_g * 1000).astype(int).tolist())
    kin = _kin_with(ctx, p.fit.centre_g)
    r = ctx.controller.set_gripper(p.fit.opening)
    if not r.ok:
        return SkillResult(False, f"pick failed opening gripper: {r.reason}")
    for q_via in (*p.vias, p.q_pre):
        if err := _move_q(ctx, q_via):
            return SkillResult(False, f"pick failed moving beside the {obj.label}: {err}")
    for q_step in p.going_in:
        if err := _move_q(ctx, q_step, slow=True, guard=True):
            _move_q(ctx, p.q_pre)
            return SkillResult(False, f"pick failed: bumped the {obj.label} going in from the side ({err}); "
                                      f"rescan and retry")
    if err := m._close_compliant(ctx, _Line(ctx, kin, p)):
        return SkillResult(False, f"pick failed while closing on the {obj.label}: {err}")
    time.sleep(0.3)
    # stopped well before the finger could reach the object: it's on something else
    if m._gripper_deg(ctx) > p.fit.contact_deg + JAM_SLACK_DEG:
        ctx.controller.set_gripper(p.fit.opening)
        _move_q(ctx, p.q_pre)
        return SkillResult(False, f"pick failed: the gripper jammed on something next to the "
                                  f"{obj.label}; rescan and retry")
    if not m._holding(ctx):
        ctx.controller.set_gripper(p.fit.opening)
        _move_q(ctx, p.q_pre)
        ctx.scene.set_status(obj.id, "missing", x, y)
        return SkillResult(False, f"pick failed: gripper closed on nothing at ({x:.3f}, {y:.3f}); rescan")
    # lift straight up; the first bit guarded (a finger caught on a neighbour)
    n_guarded = max(1, int(round(SIDE_LIFT_CHECK_M / LINE_STEP_M)))
    for i, q_step in enumerate(p.lift):
        if err := _move_q(ctx, q_step, slow=i < n_guarded, guard=i < n_guarded):
            if "contact" in err:
                ctx.controller.set_gripper(p.fit.opening)
                _move_q(ctx, p.q_pre)
                return SkillResult(False, f"pick failed: the gripper caught on something next to the "
                                          f"{obj.label} ({err}); rescan and retry")
            return SkillResult(False, f"grabbed the {obj.label} but couldn't lift: {err}")
    time.sleep(0.2)
    if not m._holding(ctx, lifted=True):
        ctx.scene.set_status(obj.id, "missing")
        return SkillResult(False, f"the {obj.label} slipped out while lifting")
    height = top - table
    ctx.scene.set_status(obj.id, "held", x, y)
    obj.height = round(height, 3)
    obj.width = round(width, 3)
    obj.grasp = {"style": "side", "pitch": p.pitch, "roll": p.roll, "opening": p.fit.opening,
                 "centre_g": [float(v) for v in p.fit.centre_g], "up_g": [float(v) for v in p.fit.up_g],
                 "below_m": float(p.centre[2] - table), "radius_m": width / 2}
    return SkillResult(True, f"holding {obj.id} ({obj.label})",
                       {"height_m": obj.height, "width_m": round(width, 3), "grasp": "side",
                        "gripper_deg": round(m._gripper_deg(ctx), 1), "approach_pitch": p.pitch,
                        "wrist_roll": p.roll})


def place(ctx: "SkillContext", held: "SceneObject", x: float, y: float, target: "SceneObject | None",
          where: str, surface: float) -> SkillResult | tuple[float, float]:
    """Put down an object held from the side: same pitch and roll as the grasp
    (so it stays upright), lowered straight down, released, then straight up
    with the jaw open (the object leaves through the jaw's open underside).
    Every move is checked with the held object as part of the robot. Returns
    (x, y) where it was released (the caller checks where it landed), or a
    failed SkillResult."""
    gr = held.grasp
    table = ctx.cfg.workspace.table_z_m
    centre_g = np.array(gr["centre_g"])
    kin = _kin_with(ctx, centre_g)
    z_c = surface + 0.015 + gr["below_m"]            # release ~1.5 cm above the surface
    pitch, roll = gr["pitch"], gr["roll"]
    h = held.height or 2 * gr["below_m"]
    model = GripperModel.load(ctx.cfg.gripper.fingers)
    loaded = with_held(model, centre_g, gr["up_g"], gr["below_m"], h - gr["below_m"], gr["radius_m"])
    q = ctx.controller.joint_positions()
    q_now = [q[n] for n in ARM_JOINTS]
    obst = [o for o in _obstacles(ctx, held, table) if target is None or o.label != target.label]
    if target is not None:
        tr = target.width / 2 if target.width else NEIGHBOUR_DEFAULT_R_M
        obst.append(Obstacle(target.x, target.y, tr, surface, target.label))
    c_rel = np.array([x, y, z_c])
    try:
        q_above = list(kin.ik(*(c_rel + [0, 0, PLACE_ABOVE_M]), pitch, roll, seed_deg=q_now, tool="side").q_deg)
        down = _line(kin, c_rel + [0, 0, PLACE_ABOVE_M], c_rel, pitch, roll, q_above)
        up = _line(kin, c_rel, c_rel + [0, 0, PLACE_RETREAT_M], pitch, roll, down[-1])
    except Unreachable as e:
        return SkillResult(False, f"place failed: can't reach {where} holding the {held.label} upright ({e})")
    c = _worst(loaded, [q_above, *down], ctx.cfg.gripper.closed_deg, obst, table)
    if c.dist_m < TABLE_CLEAR_M:
        return SkillResult(False, f"place failed: lowering it onto {where}, the {c.part} would hit the {c.what}")
    # getting above it: directly, or rise first and come across higher
    path = None
    for rise in (0.0, *RAISE_VIA_M):
        cand = [q_now]
        if rise:
            try:
                cand += [_raised(ctx, q_now, rise),
                         list(kin.ik(*(c_rel + [0, 0, PLACE_ABOVE_M + rise]), pitch, roll, seed_deg=q_above,
                                     tool="side").q_deg)]
            except Unreachable:
                continue
        cand.append(q_above)
        cw = _worst(loaded, cand, ctx.cfg.gripper.closed_deg, obst, table)
        if cw.dist_m >= CLEAR_M:
            path = cand[1:]
            break
    if path is None:
        return SkillResult(False, f"place failed: getting to {where}, the {cw.part} would hit the {cw.what}")
    for q_step in path:
        if err := _move_q(ctx, q_step):
            return SkillResult(False, f"place failed: can't get above {where}: {err}")
    from .manipulation import _holding
    if not _holding(ctx, lifted=True):
        return SkillResult(False, f"lost the {held.label} on the way to {where}")
    for q_step in down:
        if err := _move_q(ctx, q_step, slow=True, guard=True):
            if "contact" in err:
                break             # touched down early (target taller than assumed): let go here
            _move_q(ctx, q_above)
            return SkillResult(False, f"place failed lowering onto {where}: {err}")
    ctx.controller.set_gripper(gr["opening"])
    time.sleep(0.4)
    for q_step in up:
        if _move_q(ctx, q_step):
            break
    return (x, y)
