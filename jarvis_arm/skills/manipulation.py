"""Physical pick / place / handover sequences.

Written only against the controller, camera, ToF and grounder interfaces, so the
same code drives the MuJoCo sim now and the real arm later. Every step checks its
result and fails with a message the task agent can act on.

Pick, step by step:
    1. open to the pre-grasp angle
    2. hover high above the object's estimated (x, y)
    3. LOOK AGAIN from close up and re-locate it (the scan estimate can be a few
       cm off: tall objects project too far away, things get nudged)
    4. measure the object's top with the ToF, and refine (x, y) once more now that
       its height is known
    5. approach along a line at the steepest reachable pitch: fast to just short
       of the object, then slowly with a contact guard
    6. close; the jaw stalling above `held_min_deg` means something is in it
    7. lift, and check it is still there
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..arm.kinematics import ARM_JOINTS, GRASP_IN_GRIPPER
from ..perception.grounding import ALL_OBJECTS
from ..perception.triangulate import pixel_ray
from ..world.scene import SceneObject, labels_compatible
from .registry import SkillResult

if TYPE_CHECKING:
    from .context import SkillContext

log = logging.getLogger(__name__)

HOVER_Z_M = 0.12          # grasp-point height while looking / travelling
CLEAR_M = 0.03            # fast approach stops this far back along the approach line
MAX_GRASP_DEPTH_M = 0.04  # never grip deeper than this below an object's top
PROBE_ABOVE_TABLE_M = 0.02  # the ToF beam is aimed through this point on the object
SLOW_DPS = 30
CLOSE_TIME_S = 1.5           # the jaw stalls on the object, so closing ends on time, not on arrival
CLOSE_SETTLE_S = 0.4         # telemetry runs at 5 Hz: wait for post-move readings
CLOSE_STRAIN_PCT = 35        # arm load change while closing that means "squeezing it into the table"
CLOSE_EASE_STEP_M = 0.001    # ...then back up the approach line this much at a time (servos saturate at ~1 mm error)
CLOSE_EASE_MAX_M = 0.005     # more than this and the object slides out of the fingertips
SETTLE_S = 0.3
MAX_REFINE_SHIFT_M = 0.06 # a re-detection further than this from the estimate is a different object
DEFAULT_TARGET_H_M = 0.05 # assumed height of a place target we haven't measured
# Guarded approach: a finger landing on a rim shoves the gripper joint (load
# guard); anything else blocking the arm makes a joint stop short (stall guard).
# Arm-joint LOADS are not used: on this arm gravity alone swings them by >100%
# between nearby poses (false alarms in sim).
GUARD = {"gripper": 25.0}
DEFAULT_NEIGHBOUR_R_M = 0.04   # assumed radius of a neighbour we have no width for
# Preference order. Square-ish objects are only gripped well face-on, so the
# square-on rolls come first; diagonal ones only when nothing else is clear.
# TODO: estimate each object's yaw from the hover image and align to it.
ROLL_CANDIDATES = (0.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0)

@dataclass(frozen=True)
class FingerGeom:
    """Finger geometry that pick/place depends on (gripper frame, metres).

    fixed_inner_x:   inner face of the fixed finger
    moving_sweep:    points the moving finger passes through while closing from the
                     pre-grasp angle (at 70, 45, 20 deg); none may come near a neighbour
    table_clear:     lowest grasp point above the table (fixed fingertip depth below
                     the grasp point + ~6 mm)
    """
    fixed_inner_x: float
    moving_sweep: tuple[tuple[float, float, float], ...]
    table_clear: float
    tof_decides_hold: bool = False   # once lifted, the palm ToF (not the jaw angle) says "holding"


FINGERS = {
    # stock rigid jaw: from the sim pad geometry
    "stock": FingerGeom(-0.0105, ((0.072, 0.0, -0.048), (0.053, 0.0, -0.071), (0.035, 0.0, -0.085)), 0.022),
    # XLeRobot Fin-Ray (drivers/finray.py): fin mid-face AND tip at each angle; the
    # fixed fin tip reaches 19 mm below the grasp point
    "finray": FingerGeom(-0.0142, ((0.066, 0.0, -0.053), (0.097, 0.0, -0.066), (0.049, 0.0, -0.069),
                                   (0.072, 0.0, -0.094), (0.027, 0.0, -0.077), (0.037, 0.0, -0.109)), 0.025,
                         tof_decides_hold=True),
}


def _fingers(ctx: "SkillContext") -> FingerGeom:
    return FINGERS[ctx.cfg.gripper.fingers]
FINGER_GAP_M = 0.003             # leave this between the object and the fixed finger
DEFAULT_WIDTH_M = 0.04           # assumed object width if the camera can't measure it
JAW_CLEARANCE_M = 0.02    # gap to keep between the moving finger's sweep and a neighbour's edge
TOF_HELD_MAX_MM = 60       # palm ToF reading that means "an object is between the fingers"
LIFT_CHECK_M = 0.02        # first part of the lift is guarded: a jaw caught on a neighbour stalls it
_NEGATIVE = re.compile(r"\b(no|not yet|wait|hold on|don'?t|stop)\b", re.I)
_TAKEN = re.compile(r"\b(got it|got them|have it|i'?ve got|took it|thanks?|thank you|ok(ay)?|yes|yeah|yep|"
                    r"let go|release( it)?|done)\b", re.I)


def too_far(obj: SceneObject, dist: float, limit: float) -> SkillResult:
    return SkillResult(False, f"the {obj.label} is {dist * 100:.0f} cm away; I can only pick up to "
                              f"{limit * 100:.0f} cm. Ask the user to move it closer, then rescan.",
                       {"distance_m": round(dist, 3), "max_pick_m": limit})


def handover_reply(ans: str) -> str:
    """'take' = let go, 'wait' = keep holding and keep listening, 'other' = the user
    said something else (e.g. a new instruction): keep holding and hand it back to
    the planner. Only a clear yes releases: an unrelated sentence dropped the
    object in a live sim test (2026-11-28)."""
    if _NEGATIVE.search(ans):
        return "wait"
    return "take" if _TAKEN.search(ans) else "other"



# ----------------------------------------------------------------- helpers
def _table(ctx: "SkillContext") -> float:
    return ctx.cfg.workspace.table_z_m


def _gripper_deg(ctx: "SkillContext") -> float:
    return ctx.controller.joint_positions()["gripper"]


def _holding(ctx: "SkillContext", lifted: bool = False) -> bool:
    """Is something in the jaws?

    On the table (not lifted) only the jaw can tell: it stalled short of closed.
    Once LIFTED, off the table, the palm ToF reads short only if an object sits
    between the fingers. For Fin-Ray fingers the ToF DECIDES: the soft fins make
    the jaw angle wrong both ways (bent fins let it close past the threshold while
    holding; a fin pressed on something kept it open with the cup already on the
    table - 5 false successes in the first 50-trial eval, 2026-11-30). For the stock
    jaw the angle is reliable and the ToF only backs it up (its beam misses objects
    narrower than ~25 mm)."""
    jaw = _gripper_deg(ctx) > ctx.cfg.gripper.closed_deg + ctx.cfg.gripper.held_min_deg
    if not lifted:
        return jaw
    mm = ctx.tof.read_mm()
    seen = mm is not None and mm <= TOF_HELD_MAX_MM
    if _fingers(ctx).tof_decides_hold and mm is not None:
        return seen
    return jaw or seen


class Approach:
    """A straight line the gripper travels along to reach a point, at a fixed pitch.

    The SO-101 can only point straight down close in and low, so most approaches
    are tilted. Tilted approaches must happen ALONG the line (not by hovering
    straight above): that keeps the jaws, the ToF beam (which shoots along the
    same line) and the descent all aimed at the target."""

    def __init__(self, ctx: "SkillContext", x: float, y: float, z: float, pitch_deg: float,
                 roll_deg: float = 0.0):
        self.ctx, self.pitch, self.roll = ctx, pitch_deg, roll_deg
        self.target = np.array([x, y, z], float)
        az, p = math.atan2(y, x), math.radians(pitch_deg)
        self.a = np.array([math.cos(p) * math.cos(az), math.cos(p) * math.sin(az), math.sin(p)])

    @classmethod
    def plan(cls, ctx: "SkillContext", x: float, y: float, z: float,
             hover_z: float = HOVER_Z_M, min_hover_z: float | None = None,
             avoid: list[tuple[float, float, float]] = ()) -> "Approach | None":
        """Steepest pitch for which the target AND a hover point on its line are
        reachable. Prefers a high hover (wide camera view); objects close to the
        base can only be approached from a lower one."""
        kin = ctx.controller.kin
        low = max(z + 0.05, min_hover_z or 0.0)
        hovers = [h for h in (hover_z, hover_z - 0.02, hover_z - 0.04) if h >= low] or [max(low, hover_z)]
        for p in kin.PITCH_LADDER:
            ap = cls(ctx, x, y, z, p)
            try:
                kin.ik(*ap.target, p, tool="grasp")
            except Exception:  # noqa: BLE001 - Unreachable: try a shallower pitch
                continue
            for h in hovers:
                try:
                    kin.ik(*ap.at_height(h), p, tool="grasp")
                    ap.hover_z = h
                    ap.choose_roll(avoid)
                    return ap
                except Exception:  # noqa: BLE001
                    continue
        return None

    def choose_roll(self, avoid: list[tuple[float, float, float]]) -> None:
        """First roll (in preference order) whose moving-finger sweep stays
        JAW_CLEARANCE_M from the edge of every (x, y, radius) in `avoid`;
        else the clearest one."""
        if not avoid:
            return
        from ..arm.kinematics import fk_frames, transform
        kin = self.ctx.controller.kin
        best, best_score = self.roll, -1.0
        for roll in ROLL_CANDIDATES:
            if not kin.lo[4] <= roll <= kin.hi[4]:
                continue
            try:
                sol = kin.ik(*self.target, self.pitch, roll, tool="grasp")
            except Exception:  # noqa: BLE001
                continue
            g = fk_frames(sol.q_deg)["wrist_roll"]
            sweep = [(g @ transform(None, p))[:3, 3] for p in _fingers(self.ctx).moving_sweep]
            score = min(math.hypot(j[0] - ax, j[1] - ay) - ar for j in sweep for ax, ay, ar in avoid)
            if score >= JAW_CLEARANCE_M:
                self.roll = roll
                return
            if score > best_score:
                best, best_score = roll, score
        self.roll = best

    hover_z: float = HOVER_Z_M

    def hover(self) -> np.ndarray:
        return self.at_height(self.hover_z)

    def closing_axis(self) -> np.ndarray:
        """World direction the moving jaw closes FROM (gripper +X) at the target."""
        from ..arm.kinematics import fk_frames
        sol = self.ctx.controller.kin.ik(*self.target, self.pitch, self.roll, tool="grasp")
        return fk_frames(sol.q_deg)["wrist_roll"][:3, 0].copy()

    def back(self, dist: float) -> np.ndarray:
        return self.target - self.a * dist

    def at_height(self, z: float) -> np.ndarray:
        """The point on the line at height z (above the target)."""
        return self.back((z - self.target[2]) / -self.a[2])

    def move(self, point: np.ndarray, slow: bool = False) -> str | None:
        r = self.ctx.controller.move_tool(*point, pitch_deg=self.pitch, roll_deg=self.roll, tool="grasp",
                                          speed_dps=SLOW_DPS if slow else None,
                                          guard_load_pct=GUARD if slow else None, stall_guard=slow)
        return None if r.ok else r.reason

    def retarget(self, x: float, y: float, z: float | None = None) -> None:
        hz = self.hover_z
        self.__init__(self.ctx, x, y, self.target[2] if z is None else z, self.pitch, self.roll)
        self.hover_z = hz


def _fresh_frame(ctx: "SkillContext"):
    t_ready = time.monotonic() + SETTLE_S
    deadline = t_ready + 3.0
    while time.monotonic() < deadline:
        f = ctx.camera.latest()
        if f is not None and f.t >= t_ready:
            return f
        time.sleep(0.02)
    return None


def _relocate(ctx: "SkillContext", obj: SceneObject, x: float, y: float, z_plane: float,
              measure: list | None = None) -> tuple[float, float] | None:
    """Look again from the current pose; return the detection of `obj` nearest
    the current estimate, projected onto the plane at height z_plane. If
    `measure` is a list, the object's width (m, from its bounding box) is
    appended to it when available."""
    if ctx.pixel_to_table is None:
        return None
    frame = _fresh_frame(ctx)
    if frame is None:
        return None
    try:
        dets = ctx.grounder.ground(frame.image, obj.label, boxes=measure is not None)
    except Exception as e:  # noqa: BLE001 - vision failing is not fatal here
        log.warning("relocate %s failed: %s", obj.label, e)
        return None
    best, best_d, best_det = None, MAX_REFINE_SHIFT_M, None
    for d in dets:
        xy = ctx.pixel_to_table(*d.point_px, z_plane)
        if xy is None:
            continue
        dist = math.hypot(xy[0] - x, xy[1] - y)
        if dist < best_d:
            best, best_d, best_det = xy, dist, d
    if measure is not None and best_det is not None and best_det.box_px:
        x1, y1, x2, y2 = best_det.box_px
        c = [ctx.pixel_to_table(u, v, z_plane) for u, v in ((x1, y1), (x2, y1), (x1, y2))]
        if all(c):
            sides = [math.dist(c[0], c[1]), math.dist(c[0], c[2])]
            measure.append(min(sides))
    return best


def _look_around(ctx: "SkillContext", obj: SceneObject, x: float, y: float,
                 z_plane: float) -> tuple[tuple[float, float] | None, tuple | None]:
    """Close-up look at EVERYTHING near the target: re-locate the target, and add
    its neighbours (with sizes) to the scene so the jaw can be steered clear of
    them, even if nobody scanned the table first. Returns the target's (x, y) on
    the plane at z_plane and its viewing ray (for triangulation), or (None, None)."""
    if ctx.pixel_to_table is None or (frame := _fresh_frame(ctx)) is None:
        return None, None
    try:
        dets = ctx.grounder.ground(frame.image, ALL_OBJECTS, boxes=True)
    except Exception as e:  # noqa: BLE001
        log.warning("look-around failed: %s", e)
        return None, None
    target, best_d, others = None, MAX_REFINE_SHIFT_M, []
    for d in dets:
        xy = ctx.pixel_to_table(*d.point_px, z_plane)
        if xy is None:
            continue
        width = None
        if d.box_px:
            x1, y1, x2, y2 = d.box_px
            c = [ctx.pixel_to_table(u, v) for u, v in ((x1, y1), (x2, y1), (x1, y2))]
            if all(c):
                width = min(math.dist(c[0], c[1]), math.dist(c[0], c[2]))
        dist = math.hypot(xy[0] - x, xy[1] - y)
        if labels_compatible(d.label, obj.label) and dist < best_d:
            if target is not None:
                others.append(target[1:4])
            ray = pixel_ray(ctx.pixel_to_table, *d.point_px, _table(ctx))
            target, best_d = (xy, d.label, xy, width, ray), dist
        else:
            others.append((d.label, xy, width))
    for label, xy, width in others:
        if math.hypot(xy[0] - x, xy[1] - y) > 0.02:      # don't add the target twice
            ctx.scene.observe(label, xy[0], xy[1], 1.0, width=width)
    return (target[0], target[4]) if target else (None, None)


def _tof_hit(ctx: "SkillContext") -> np.ndarray | None:
    """3-D point the ToF beam hits (None = nothing in range)."""
    mm = ctx.tof.read_mm()
    if mm is None:
        return None
    p, a = ctx.controller.tool_pose("tof")
    return np.array(p) + np.array(a) * mm / 1000.0


def _tof_probe(ctx: "SkillContext", ap: "Approach") -> np.ndarray | None:
    """ToF hit with the BEAM (not the grasp point) on the approach line.

    Stock layout: the beam runs through the grasp point, so read from the hover.
    Fin-Ray: it sits 22 mm from the grasp point along the closing axis, so slide
    the hover by that much for the reading. Far out the hover is already at the
    edge of reach and the slide can push it over; then tilt up to 20 deg shallower
    (the hit point comes from the arm's actual pose, so a tilted beam still
    measures the top). The planned pitch is restored by the next approach move.
    (Sliding the "tof" tool point directly does not work: the 5-joint IK cannot
    place a point that sits sideways of the arm's plane.)"""
    tools = ctx.controller.kin.tools
    dx = tools["grasp"][0] - tools["tof"][0]
    if abs(dx) < 0.002:
        return _tof_hit(ctx)
    pitch = ap.pitch
    try:
        for dp in (0, 10, 20):
            ap.pitch = min(pitch + dp, -30.0)
            try:
                err = ap.move(ap.hover() + ap.closing_axis() * dx)
            except Exception as e:  # noqa: BLE001 - the closing-axis IK can be unreachable too
                err = str(e)
            if err is None:
                return _tof_hit(ctx)
            log.debug("ToF probe at pitch %.0f: %s", ap.pitch, err)
    finally:
        ap.pitch = pitch
    log.info("ToF probe: no reachable pose puts the beam on the target; reading from the hover")
    ap.move(ap.hover())
    return _tof_hit(ctx)


# ----------------------------------------------------------------- pick
def _neighbours(ctx: "SkillContext", *exclude: SceneObject | None) -> list[tuple[float, float, float]]:
    """(x, y, radius) of every other object on the table."""
    skip = {o.id for o in exclude if o is not None}
    return [(o.x, o.y, o.width / 2 if o.width else DEFAULT_NEIGHBOUR_R_M) for o in ctx.scene.all()
            if o.id not in skip and o.status in ("on_table", "placed")]


def pick(ctx: "SkillContext", obj: SceneObject) -> SkillResult:
    g, table = ctx.cfg.gripper, _table(ctx)
    x, y = obj.x, obj.y
    ap = Approach.plan(ctx, x, y, table + PROBE_ABOVE_TABLE_M, avoid=_neighbours(ctx, obj))
    if ap is None:
        return SkillResult(False, f"pick failed: no reachable approach to the {obj.label} at ({x:.2f}, {y:.2f})")
    r = ctx.controller.set_gripper(g.pregrasp_deg)
    if not r.ok:
        return SkillResult(False, f"pick failed opening gripper: {r.reason}")
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"pick failed: can't get above the {obj.label}: {err}")

    # 1. Look again from close up at everything nearby (height unknown yet:
    #    assume small), re-aim, and re-plan the wrist roll around the neighbours.
    xy, _ray = _look_around(ctx, obj, x, y, table + PROBE_ABOVE_TABLE_M)
    if xy:
        x, y = xy
        ap.retarget(x, y)
    # (Triangulating scan + close-up rays gives the true centre of tall objects
    # - perception/triangulate.py, exact in sim - but using it to re-aim here made
    # Fin-Ray cup grasps worse and didn't move the 50-trial rate: not wired in yet.
    # See notes/HANDOFF.md, 2026-11-30.)
    ap.choose_roll(_neighbours(ctx, obj))
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"pick failed re-aiming at the {obj.label}: {err}")
    # 2. Put the ToF beam on the approach line through the object: its first hit
    #    is the object's top. (Fin-Ray: the beam sits 22 mm from the grasp point,
    #    so slide over by that much along the closing axis for this reading.)
    hit = _tof_probe(ctx, ap)
    if hit is None or hit[2] < table + 0.008:
        return SkillResult(False, f"pick failed: ToF sees only the table where the {obj.label} should be "
                                  f"(moved? rescan)", {"x": round(x, 3), "y": round(y, 3)})
    top = float(hit[2])
    # 3. Look once more now the height is known. A detector points at the middle
    #    of what it sees, so project onto the object's MID-height plane. Also
    #    measure its width from the bounding box (at its top, nearest the camera).
    widths: list[float] = []
    if xy := _relocate(ctx, obj, x, y, (top + table) / 2, measure=widths):
        if math.hypot(xy[0] - x, xy[1] - y) > 0.004:
            x, y = xy
    width = widths[0] if widths else DEFAULT_WIDTH_M
    height = top - table
    if math.hypot(x, y) > ctx.cfg.workspace.max_pick_radius_m:      # exact now that the height is known
        ap.move(ap.hover())
        return too_far(obj, math.hypot(x, y), ctx.cfg.workspace.max_pick_radius_m)
    z_grasp = max(top - min(0.5 * height, MAX_GRASP_DEPTH_M), table + _fingers(ctx).table_clear)
    ap.retarget(x, y, z_grasp)
    # Put the object just inside the FIXED finger, not mid-gap: the moving finger
    # swings in an arc, and a short swing meets the object's side instead of
    # pressing down on its top edge. Shift the grasp point along the closing axis.
    want_x = _fingers(ctx).fixed_inner_x + width / 2 + FINGER_GAP_M
    shift = GRASP_IN_GRIPPER[0] - want_x
    if shift > 0.001:
        close_axis = ap.closing_axis()
        ap.target = ap.target + close_axis * shift

    # 4. Approach along the line: fast to just short of it, then slow and guarded.
    if err := ap.move(ap.back(CLEAR_M)):
        return SkillResult(False, f"pick failed approaching the {obj.label}: {err}")
    if err := ap.move(ap.target, slow=True):
        ap.move(ap.hover())
        return SkillResult(False, f"pick failed: bumped the {obj.label} on the way in ({err}); "
                                  f"it may be off-centre - rescan and retry")

    # 5. Close; a jaw that stalls part-way is holding something.
    if err := _close_compliant(ctx, ap):
        return SkillResult(False, f"pick failed while closing on the {obj.label}: {err}")
    time.sleep(0.3)
    if _gripper_deg(ctx) > g.pregrasp_deg - 20:
        # The jaw barely moved: it is jammed against something, not gripping.
        ctx.controller.set_gripper(g.pregrasp_deg)
        ap.move(ap.hover())
        return SkillResult(False, f"pick failed: the gripper jammed on something next to the "
                                  f"{obj.label}; rescan and retry")
    if not _holding(ctx):
        ctx.controller.set_gripper(g.pregrasp_deg)
        ap.move(ap.hover())
        ctx.scene.set_status(obj.id, "missing", x, y)
        return SkillResult(False, f"pick failed: gripper closed on nothing at ({x:.3f}, {y:.3f}); rescan")
    # 6. Lift back out along the line, and check it's still there. The first
    #    couple of cm are guarded: if a finger is jammed on something else
    #    (the "holding" reading was a jaw stuck on a neighbour), let go.
    if err := ap.move(ap.back(LIFT_CHECK_M), slow=True):
        if "contact" in err:
            ctx.controller.set_gripper(g.pregrasp_deg)
            ap.move(ap.hover())
            return SkillResult(False, f"pick failed: the gripper caught on something next to the "
                                      f"{obj.label} ({err}); rescan and retry")
        return SkillResult(False, f"grabbed the {obj.label} but couldn't lift: {err}")
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"grabbed the {obj.label} but couldn't lift: {err}")
    time.sleep(0.2)
    if not _holding(ctx, lifted=True):
        ctx.scene.set_status(obj.id, "missing")
        return SkillResult(False, f"the {obj.label} slipped out while lifting")

    ctx.scene.set_status(obj.id, "held", x, y)
    obj.height = round(height, 3)
    return SkillResult(True, f"holding {obj.id} ({obj.label})",
                       {"height_m": obj.height, "width_m": round(width, 3), "gripper_deg": round(_gripper_deg(ctx), 1),
                        "approach_pitch": ap.pitch, "wrist_roll": ap.roll})


# ----------------------------------------------------------------- place
def place(ctx: "SkillContext", held: SceneObject, x: float, y: float, target: SceneObject | None,
          where: str) -> SkillResult:
    """Lower the held object onto (x, y): onto `target`'s top, or the table."""
    g, table = ctx.cfg.gripper, _table(ctx)
    held_h = held.height or 0.03
    hang = held_h - min(0.5 * held_h, MAX_GRASP_DEPTH_M)   # object bottom is this far below the grasp point
    surface = table + (target.height or DEFAULT_TARGET_H_M) if target is not None else table
    z_release = surface + hang + 0.015                        # let go ~1.5 cm above the surface
    z_travel = max(HOVER_Z_M, z_release + 0.05)

    ap = Approach.plan(ctx, x, y, z_release, hover_z=z_travel, min_hover_z=z_release + 0.04,
                       avoid=_neighbours(ctx, held, target))
    if ap is None:
        return SkillResult(False, f"place failed: no reachable approach to {where}")
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"place failed: can't get above {where}: {err}")
    # Check the grip HERE, still in the air: lower down the ToF could see the target.
    if not _holding(ctx, lifted=True):
        return SkillResult(False, f"lost the {held.label} on the way to {where}")
    if target is not None:
        # Re-locate the target from close up (its scan position can be a few cm off).
        mid = table + (target.height or DEFAULT_TARGET_H_M) / 2
        if xy := _relocate(ctx, target, x, y, mid):
            if math.hypot(xy[0] - x, xy[1] - y) > 0.004:
                x, y = xy
                ap.retarget(x, y)
                if err := ap.move(ap.hover()):
                    return SkillResult(False, f"place failed re-aiming at {where}: {err}")
    if err := ap.move(ap.target, slow=True):
        if "contact" not in err:
            ap.move(ap.hover())
            return SkillResult(False, f"place failed lowering onto {where}: {err}")
        # Touched down earlier than expected (target taller than assumed): that's
        # fine for placing - let go right here.
    ctx.controller.set_gripper(g.pregrasp_deg)
    time.sleep(0.4)
    ap.move(ap.hover())
    ctx.scene.set_status(held.id, "placed", x, y)
    return SkillResult(True, f"placed {held.id} ({held.label}) on {where}")


# ----------------------------------------------------------------- handover
def _close_compliant(ctx: "SkillContext", ap: Approach) -> str | None:
    """Close the jaw, easing the arm back up the approach line if it starts to strain.

    On a tilted approach the closing jaw squeezes the object down into the
    table; the table pushes the gripper up and the arm servos fight it. Far from
    the base (less leverage) that saturated shoulder_lift/elbow_flex until the
    overload watchdog halted the arm (seen in sim at >= 0.23 m, 2026-11-28).
    Backing off a few mm relieves the wedge without letting go."""
    g = ctx.cfg.gripper
    time.sleep(CLOSE_SETTLE_S)            # loads right after a move are deceleration, not gravity
    baseline = _arm_loads(ctx)
    r = ctx.controller.set_gripper(g.closed_deg, wait=False)
    if not r.ok:
        return r.reason
    eased, deadline = 0.0, time.monotonic() + CLOSE_TIME_S
    while time.monotonic() < deadline:
        time.sleep(0.05)
        # The table pushing the gripper UP shows as a rise in shoulder_lift/elbow_flex load.
        strain = float((_arm_loads(ctx) - baseline)[1:3].max())
        if strain > CLOSE_STRAIN_PCT and eased < CLOSE_EASE_MAX_M:
            eased += CLOSE_EASE_STEP_M
            if err := ap.move(ap.back(eased)):
                return err
            deadline = max(deadline, time.monotonic() + 0.3)   # give the jaw time to finish
    return None


def _arm_loads(ctx: "SkillContext") -> np.ndarray:
    tel = ctx.controller.telemetry()
    return np.array([tel[n].load_pct if n in tel else 0.0 for n in ARM_JOINTS[:4]])


def handover(ctx: "SkillContext", held: SceneObject) -> SkillResult:
    """Hold the object out at the fixed handover pose; release when the user says
    so ("got it") or pulls on it. Never moves toward the person."""
    h = ctx.cfg.handover
    r = ctx.controller.move_tool(h.x, h.y, h.z, pitch_deg=h.pitch_deg, tool="grasp", speed_dps=h.speed_dps)
    if not r.ok:
        return SkillResult(False, f"handover failed: can't reach the handover pose: {r.reason}")
    time.sleep(0.5)
    if not _holding(ctx, lifted=True):       # never offer an empty gripper
        ctx.scene.set_status(held.id, "missing")
        return SkillResult(False, f"dropped the {held.label} on the way to you; rescan")
    baseline = _arm_loads(ctx)
    grip0 = _gripper_deg(ctx)

    def tugged() -> bool:
        return (float(np.abs(_arm_loads(ctx) - baseline).max()) > h.tug_load_pct
                or abs(_gripper_deg(ctx) - grip0) > 3.0)

    question = f"Here's the {held.label}. Take it and say 'got it'."
    deadline = time.monotonic() + h.timeout_s
    speak = True
    while (remaining := deadline - time.monotonic()) > 0:
        ans = ctx.ask_user(question, poll=tugged, timeout_s=remaining, speak=speak)
        speak = False
        if ans is None:
            break
        reply = "take" if ans == "<poll>" else handover_reply(ans)
        if reply == "other":
            return SkillResult(False, f"still holding the {held.label}: the user said '{ans}' instead of "
                                      f"taking it", {"user_said": ans})
        if reply == "take":
            ctx.controller.set_gripper(ctx.cfg.gripper.pregrasp_deg)
            time.sleep(1.0)
            ctx.controller.move_to_named("home", speed_dps=h.speed_dps)
            ctx.scene.set_status(held.id, "given")
            how = "felt you take it" if ans == "<poll>" else f"you said '{ans}'"
            return SkillResult(True, f"handed over {held.id} ({held.label}); {how}")
    return SkillResult(False, f"nobody took the {held.label} within {h.timeout_s:.0f}s; still holding it")
