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
from ..perception.triangulate import pixel_ray, triangulate
from ..world.scene import SceneObject, labels_compatible
from . import side_grasp
from .scan import _look
from .registry import SkillResult

if TYPE_CHECKING:
    from .context import SkillContext

log = logging.getLogger(__name__)

HOVER_Z_M = 0.12          # grasp-point height while looking / travelling
CLEAR_M = 0.03            # fast approach stops this far back along the approach line
MAX_GRASP_DEPTH_M = 0.04  # never grip deeper than this below an object's top
PROBE_ABOVE_TABLE_M = 0.02  # the ToF beam is aimed through this point on the object
LOOK_HEIGHTS_M = (0.22, 0.19, 0.16)   # grasp-point heights for the safe first look at a target
LOOK_OUTWARD_M = (0.0, 0.04, 0.08)     # ...straight above it, else this much further from the base
HOVER_MARGIN_M = 0.005      # fingertips this far above a measured top while hovering
MAX_TRI_MID_M = 0.15        # a triangulated middle higher than this is a bad crossing
SLOW_DPS = 30
CLOSE_TIME_S = 1.5           # the jaw stalls on the object, so closing ends on time, not on arrival
CLOSE_SETTLE_S = 0.4         # telemetry runs at 5 Hz: wait for post-move readings
CLOSE_STRAIN_PCT = 35        # arm load change while closing that means "squeezing it into the table"
CLOSE_EASE_STEP_M = 0.001    # ...then back up the approach line this much at a time (servos saturate at ~1 mm error)
CLOSE_EASE_MAX_M = 0.005     # more than this and the object slides out of the fingertips
SETTLE_S = 0.3
MAX_REFINE_SHIFT_M = 0.06 # a re-detection further than this from the estimate is a different object
DEFAULT_TARGET_H_M = 0.05 # assumed height of a place target we haven't measured
PLACE_NUDGE_MAX_M = 0.025  # release up to this far off a wide target's centre if the centre is out of reach
PLACE_NUDGE_FRAC = 0.4     # ...and at most this fraction of its (over-estimated) radius
PLACE_LAND_TOL_M = 0.04    # a placed object's centre this close to the release point counts as placed
PLACE_LAND_FRAC = 0.35     # ...or within this fraction of a wide target's (over-estimated) width
PLACE_LOOK_M = 0.25        # after letting go, look this far around for where it went
PLACE_RELOOK_UP_M = (0.04, 0.08)   # ...and if hidden by the jaw, again from this much higher up the line
HELD_TOP_MAX_M = 0.03      # a held object's top further down the axis than this = the ToF missed it
WIDE_TARGET_M = 0.08       # a target this wide (the bowl) can hold an object that slid off the release spot
PLACE_ALIGN_LOOKS = 3      # at most this many looks to line up over a place target
PLACE_ALIGN_TOL_M = 0.003  # ...stop when a look moves it by no more than this
RELEASE_LIFT_M = 0.04      # after letting go ON something, first lift straight up this far
STACK_CLEAR_M = 0.03       # after placing ON something, fingertips this far above the new top before leaving
PLACE_TOF_NEAR_M = 0.015   # after placing ON something: if the ToF beam lands this close to where we let go,
PLACE_TOF_ON_FRAC = 0.5    # ...the top it sees must be at least this fraction of the object's height above the target
# Pitches a re-planned or off-centre place may use. A held object lowered along a
# shallow line (pitch -50, wrist rolled 135) was flung out of the bowl on release
# (eval trial 40, 2026-12-02); before, that place just failed with "no approach".
PLACE_STEEP_PITCHES = (-90.0, -80.0, -70.0, -60.0)
# Guarded approach: a finger landing on a rim shoves the gripper joint (load
# guard); anything else blocking the arm makes a joint stop short (stall guard).
# Arm-joint LOADS are not used: on this arm gravity alone swings them by >100%
# between nearby poses (false alarms in sim).
GUARD = {"gripper": 25.0}
DEFAULT_NEIGHBOUR_R_M = 0.04   # assumed radius of a neighbour we have no width for
DEFAULT_NEIGHBOUR_H_M = 0.10   # ...and height, if we haven't measured it
# Carrying something across the table: its bottom (and the fingertips) this far
# above the tallest known object, and never below DEFAULT_NEIGHBOUR_H_M (the scan
# can miss things: an unseen 8 cm cup was knocked over and shoved into the drop
# spot, Fin-Ray trial 7, 2026-12-03).
CARRY_CLEAR_M = 0.02
# Preference order. Square-ish objects are only gripped well face-on, so the
# square-on rolls come first; diagonal ones only when nothing else is clear.
# +-90 come before 0: most approaches are tilted toward the base, and at roll 0
# that tilt lies ACROSS the jaws, so the pads meet a tall object's sides at an
# angle - fixed pad at its tip, moving pad at its top corner. That diagonal
# pinch twisted the 9 cm can into the table (~17 N) and the arm overloaded
# lifting it (2026-11-30). At +-90 the tilt is along the hinge and the pads
# stay parallel to the object's sides (~5 N). That is the STOCK jaw's order
# (FingerGeom.rolls); the soft Fin-Ray fins conform to the tilt and bumped
# objects far more often at +-90 (3/19 vs 13/19 on the same trials), so they
# keep roll 0 first.
# TODO: estimate each object's yaw from the hover image and align to it.
ROLL_CANDIDATES = (90.0, -90.0, 0.0, 45.0, -45.0, 135.0, -135.0)
ROLLS_ZERO_FIRST = (0.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0)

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
    tip_below_grasp: float = 0.016   # how far the fingertips reach below the grasp point
    tof_decides_hold: bool = False   # once lifted, the palm ToF (not the jaw angle) says "holding"
    # (jaw deg, innermost x of the moving finger below the palm) from the sim
    # geometry: how far from the fixed finger the moving one is at each opening
    inner_x_by_deg: tuple[tuple[float, float], ...] = ()
    rolls: tuple[float, ...] = ()    # wrist-roll preference order (ROLL_CANDIDATES if empty)


FINGERS = {
    # stock rigid jaw: from the sim pad geometry
    "stock": FingerGeom(-0.0105, ((0.072, 0.0, -0.048), (0.053, 0.0, -0.071), (0.035, 0.0, -0.085)), 0.022,
                        inner_x_by_deg=((10, 0.018), (15, 0.021), (20, 0.024), (25, 0.027), (30, 0.030),
                                        (35, 0.033), (40, 0.036), (45, 0.039), (50, 0.041), (55, 0.044),
                                        (60, 0.046), (65, 0.048), (70, 0.056))),
    # XLeRobot Fin-Ray (drivers/finray.py): fin mid-face AND tip at each angle; the
    # fixed fin tip reaches 19 mm below the grasp point
    "finray": FingerGeom(-0.0142, ((0.066, 0.0, -0.053), (0.097, 0.0, -0.066), (0.049, 0.0, -0.069),
                                   (0.072, 0.0, -0.094), (0.027, 0.0, -0.077), (0.037, 0.0, -0.109)), 0.025,
                         tip_below_grasp=0.019, tof_decides_hold=True, rolls=ROLLS_ZERO_FIRST,
                         inner_x_by_deg=((10, 0.014), (15, 0.016), (20, 0.017), (25, 0.019), (30, 0.021),
                                         (35, 0.023), (40, 0.026), (45, 0.028), (50, 0.030), (55, 0.033),
                                         (60, 0.037), (65, 0.042), (70, 0.048))),
}


def _fingers(ctx: "SkillContext") -> FingerGeom:
    return FINGERS[ctx.cfg.gripper.fingers]


def _rolls(ctx: "SkillContext") -> tuple[float, ...]:
    return _fingers(ctx).rolls or ROLL_CANDIDATES


def _opening_for(ctx: "SkillContext", far_x: float) -> float:
    """Narrowest jaw angle that keeps the moving finger JAW_OPEN_MARGIN_M beyond
    an object whose far side is at gripper-frame x = far_x. A jaw opened wider
    than needed swings a long way and hits the object hard while it closes:
    that tipped tall narrow objects (the 9 cm can, 2026-11-30)."""
    pre = ctx.cfg.gripper.pregrasp_deg
    for deg, x in _fingers(ctx).inner_x_by_deg:
        if deg >= pre:
            break
        if x >= far_x + JAW_OPEN_MARGIN_M:
            return float(deg)
    return pre
FINGER_GAP_M = 0.003             # leave this between the object and the fixed finger
JAW_OPEN_MARGIN_M = 0.008        # moving finger this far beyond the object while descending onto it
DEFAULT_WIDTH_M = 0.04           # assumed object width if the camera can't measure it
BODY_CLEARANCE_M = 0.005  # any part of the gripper (full model) closer than this to a neighbour: last resort
SELF_CLEARANCE_M = 0.003       # arm vs itself (gripper_model.self_clearance) at any planned pose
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
                 roll_deg: float | None = None):
        self.ctx, self.pitch = ctx, pitch_deg
        self.roll = _rolls(ctx)[0] if roll_deg is None else roll_deg
        self.target = np.array([x, y, z], float)
        az, p = math.atan2(y, x), math.radians(pitch_deg)
        self.a = np.array([math.cos(p) * math.cos(az), math.cos(p) * math.sin(az), math.sin(p)])

    @classmethod
    def plan(cls, ctx: "SkillContext", x: float, y: float, z: float,
             hover_z: float = HOVER_Z_M, min_hover_z: float | None = None,
             avoid: list[tuple[float, float, float, float]] = (),
             pitches: tuple[float, ...] | None = None, vertical: bool = False) -> "Approach | None":
        """Steepest pitch for which the target AND a hover point on its line are
        reachable, at the most preferred wrist roll (see ROLL_CANDIDATES and
        `avoid`). Prefers a high hover (wide camera view); objects close to the
        base can only be approached from a lower one. Reachability is checked at
        the roll actually used: the grasp point sits 2 cm off the roll axis, so a
        point reachable at one roll may not be at another."""
        ap = cls(ctx, x, y, z, ctx.controller.kin.PITCH_LADDER[0])
        ap.limits = (hover_z, min_hover_z, list(avoid))
        ap.pitches = pitches
        ap.vertical = vertical
        for p, roll, h in ap._options():
            ap._set(ap.target, p, roll, h)
            if ap.reachable(ap.hover()):
                return ap
        return None

    # (hover_z, min_hover_z, avoid) the approach was planned with: re-planning keeps them
    limits: tuple[float, float | None, list] = (HOVER_Z_M, None, [])
    pitches: tuple[float, ...] | None = None     # allowed pitches (None: the whole PITCH_LADDER)
    # Hover straight ABOVE the target and move vertically, instead of along the
    # tilted line. Placing only: near the base the line's hover lies further in and
    # higher, out of reach, while the point above isn't (cup at 17 cm: 2026-12-07).
    vertical: bool = False

    def _options(self):
        """(pitch, roll, hover_z) candidates for the current target, best first:
        steepest pitch, then roll preference, then highest hover. The target is
        reachable at each; the hover is only a candidate (check it)."""
        hover_z, min_hover_z, avoid = self.limits
        low = max(self.target[2] + 0.05, min_hover_z or 0.0)
        # highest first; the lowest allowed height itself is a candidate too, so a
        # steep pitch is kept whenever ANY safe hover is reachable at it
        hovers = sorted({h for h in (hover_z, hover_z - 0.02, hover_z - 0.04, low) if h >= low}, reverse=True)
        for p in self.pitches or self.ctx.controller.kin.PITCH_LADDER:
            probe = Approach(self.ctx, *self.target, p)
            for roll in probe.ranked_rolls(avoid):
                for h in hovers:
                    yield p, roll, h

    def _set(self, target: np.ndarray, pitch: float, roll: float, hover_z: float) -> None:
        limits, pitches = self.limits, self.pitches
        self.__init__(self.ctx, *target, pitch, roll)
        self.hover_z, self.limits, self.pitches = hover_z, limits, pitches

    def adapt(self, prepare=None, also=()) -> bool:
        """Make sure this approach still works for the current target; if not,
        re-plan it (pitch, roll, hover) within the original limits instead of
        failing. A target that moved a few mm after a closer look can fall just
        outside the reach at the old pitch (near the base: 1-7 mm, eval
        2026-11-30) while another pitch or roll reaches it fine.

        `prepare(ap)` adjusts the target for a candidate (e.g. the grasp shift
        along its closing axis); `also` are extra points `f(ap)` that must be
        reachable too. Returns False, with the approach unchanged, if nothing works."""
        base = self.target.copy()
        current = (self.pitch, self.roll, self.hover_z)

        def works(p: float, roll: float, h: float) -> bool:
            self._set(base, p, roll, h)
            if prepare is not None:
                prepare(self)
            return all(self.reachable(q) for q in (self.target, self.hover(), *(f(self) for f in also)))

        if works(*current):
            return True
        for cand in self._options():
            if cand != current and works(*cand):
                log.info("re-planned the approach: pitch %.0f roll %.0f hover %.2f (was %.0f / %.0f / %.2f)",
                         *cand, *current)
                return True
        works(*current)
        return False

    def reachable(self, point: np.ndarray, roll: float | None = None) -> bool:
        """IK reaches it, without the arm running into itself (gripper_model:
        forearm vs shoulder, camera mount vs upper arm; both overloaded in sim)."""
        from ..arm.gripper_model import GripperModel
        try:
            sol = self.ctx.controller.kin.ik(*point, self.pitch, self.roll if roll is None else roll, tool="grasp")
        except Exception:  # noqa: BLE001 - Unreachable
            return False
        return GripperModel.load(self.ctx.cfg.gripper.fingers).self_clearance(sol.q_deg) >= SELF_CLEARANCE_M

    def ranked_rolls(self, avoid: list[tuple[float, float, float, float]]) -> list[float]:
        """Wrist rolls at which the target is reachable, best first: in
        ROLL_CANDIDATES order, except that rolls whose moving-finger sweep comes
        within JAW_CLEARANCE_M of the edge of a neighbour (x, y, radius, top z) in
        `avoid` go after the clear ones, clearest first, and rolls where ANY part
        of the gripper (gripper_model: housing, camera, both fingers, jaw open)
        would touch a neighbour, at the grasp or on the last few cm down, go last.

        The sweep points rank (tuned on eval outcomes); the full model only
        vetoes. Ranking by the full model's clearance instead pushed the stock
        jaw off its +-90 rolls onto diagonal ones that missed blocks
        (stock 30 -> 24/50, Fin-Ray unchanged; eval 2026-12-03)."""
        from ..arm.gripper_model import GripperModel, Obstacle, clearance
        from ..arm.kinematics import fk_frames, transform
        kin = self.ctx.controller.kin
        model = GripperModel.load(self.ctx.cfg.gripper.fingers)
        obst = [Obstacle(ax, ay, ar, az) for ax, ay, ar, az in avoid]
        jaw = self.ctx.cfg.gripper.pregrasp_deg
        ok, crowded, touching = [], [], []
        for roll in _rolls(self.ctx):
            try:
                sol = kin.ik(*self.target, self.pitch, roll, tool="grasp")
            except Exception:  # noqa: BLE001 - out of range or unreachable at this roll
                continue
            if model.self_clearance(sol.q_deg) < SELF_CLEARANCE_M:     # the arm would hit itself
                continue
            if not avoid:
                ok.append(roll)
                continue
            g = fk_frames(sol.q_deg)["wrist_roll"]
            sweep = [(g @ transform(None, p))[:3, 3] for p in _fingers(self.ctx).moving_sweep]
            score = min(math.hypot(j[0] - ax, j[1] - ay) - ar for j in sweep for ax, ay, ar, _ in avoid)
            body = math.inf
            for back in (0.0, CLEAR_M):
                try:
                    q = sol.q_deg if not back else kin.ik(*self.back(back), self.pitch, roll, seed_deg=sol.q_deg,
                                                          tool="grasp").q_deg
                except Exception:  # noqa: BLE001
                    continue
                pts, names = model.world_points(q, jaw, ("gripper", "jaw"))
                body = min(body, clearance(pts, names, obst, None).dist_m)
            if body < BODY_CLEARANCE_M:
                touching.append((roll, body))
            else:
                (ok if score >= JAW_CLEARANCE_M else crowded).append((roll, score))
        if avoid:
            ok = ([r for r, _ in ok] + [r for r, _ in sorted(crowded, key=lambda rs: -rs[1])]
                  + [r for r, _ in sorted(touching, key=lambda rs: -rs[1])])
        return ok

    def choose_roll(self, avoid: list[tuple[float, float, float, float]]) -> None:
        """Re-pick the roll (e.g. after a closer look at the neighbours), keeping
        the current hover reachable."""
        for roll in self.ranked_rolls(avoid):
            if self.reachable(self.hover(), roll):
                self.roll = roll
                return

    hover_z: float = HOVER_Z_M

    def hover(self) -> np.ndarray:
        return self.at_height(self.hover_z)

    def closing_axis(self) -> np.ndarray:
        """World direction the moving jaw closes FROM (gripper +X) at the target."""
        from ..arm.kinematics import fk_frames
        sol = self.ctx.controller.kin.ik(*self.target, self.pitch, self.roll, tool="grasp")
        return fk_frames(sol.q_deg)["wrist_roll"][:3, 0].copy()

    def back(self, dist: float) -> np.ndarray:
        if self.vertical:
            return self.target + np.array([0.0, 0.0, dist])
        return self.target - self.a * dist

    def at_height(self, z: float) -> np.ndarray:
        """The point on the line at height z (above the target)."""
        if self.vertical:
            return np.array([self.target[0], self.target[1], z])
        return self.back((z - self.target[2]) / -self.a[2])

    def move(self, point: np.ndarray, slow: bool = False) -> str | None:
        r = self.ctx.controller.move_tool(*point, pitch_deg=self.pitch, roll_deg=self.roll, tool="grasp",
                                          speed_dps=SLOW_DPS if slow else None,
                                          guard_load_pct=GUARD if slow else None, stall_guard=slow)
        return None if r.ok else r.reason

    def retarget(self, x: float, y: float, z: float | None = None) -> None:
        """Aim at a new point, keeping pitch/roll/hover (call adapt() to re-plan
        them if they no longer reach)."""
        self._set(np.array([x, y, self.target[2] if z is None else z], float), self.pitch, self.roll, self.hover_z)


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
              measure: list | None = None, measure_z: float | None = None,
              search_m: float | None = None, rays: list | None = None) -> tuple[float, float] | None:
    """Look again from the current pose; return the detection of `obj` nearest
    the current estimate, projected onto the plane at height z_plane (None if
    nothing within `search_m`, default MAX_REFINE_SHIFT_M: further away is
    another object). If `measure` is a list, the object's width (m, from its
    bounding box) is appended to it when available, measured on the plane at measure_z (default
    z_plane). Seen from above, the box's outline is the object's TOP edge (the
    nearest part looks biggest), so measure there: projected onto the
    mid-height plane, the 40 mm can measured 71 mm (2026-11-30)."""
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
    best, best_d, best_det = None, search_m or MAX_REFINE_SHIFT_M, None
    for d in dets:
        xy = ctx.pixel_to_table(*d.point_px, z_plane)
        if xy is None:
            continue
        dist = math.hypot(xy[0] - x, xy[1] - y)
        if dist < best_d:
            best, best_d, best_det = xy, dist, d
    if measure is not None and best_det is not None and best_det.box_px:
        x1, y1, x2, y2 = best_det.box_px
        mz = z_plane if measure_z is None else measure_z
        c = [ctx.pixel_to_table(u, v, mz) for u, v in ((x1, y1), (x2, y1), (x1, y2))]
        if all(c):
            sides = [math.dist(c[0], c[1]), math.dist(c[0], c[2])]
            measure.append(min(sides))
    if rays is not None and best_det is not None:
        rays.append(pixel_ray(ctx.pixel_to_table, *best_det.point_px, _table(ctx)))
    return best


def _look_around(ctx: "SkillContext", obj: SceneObject, x: float, y: float,
                 z_plane: float, skip_label: str | None = None,
                 widths: list | None = None) -> tuple[tuple[float, float] | None, tuple | None]:
    """Close-up look at EVERYTHING near the target: re-locate the target, and add
    its neighbours (with sizes) to the scene so the jaw can be steered clear of
    them, even if nobody scanned the table first. Returns the target's (x, y) on
    the plane at z_plane and its viewing ray (for triangulation), or (None, None).
    skip_label: ignore detections with this label (the object in the gripper, which
    hangs in view: it is neither the target nor a neighbour on the table)."""
    if ctx.pixel_to_table is None or (frame := _fresh_frame(ctx)) is None:
        return None, None
    try:
        dets = ctx.grounder.ground(frame.image, ALL_OBJECTS, boxes=True)
    except Exception as e:  # noqa: BLE001
        log.warning("look-around failed: %s", e)
        return None, None
    target, best_d, others = None, MAX_REFINE_SHIFT_M, []
    for d in dets:
        if skip_label is not None and d.label == skip_label:
            continue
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
                others.append(target[1:5])
            ray = pixel_ray(ctx.pixel_to_table, *d.point_px, _table(ctx))
            target, best_d = (xy, d.label, xy, width, ray, d.point_px), dist
        else:
            others.append((d.label, xy, width, d.point_px))
    table = _table(ctx)
    if widths is not None and target is not None and target[3] is not None:
        widths.append(target[3])
    for label, xy, width, px in others:
        if math.hypot(xy[0] - x, xy[1] - y) <= 0.02:     # don't add the target twice
            continue
        o = ctx.scene.observe(label, xy[0], xy[1], 1.0, width=width)
        # A neighbour the scan saw from elsewhere: two views give its height, so
        # planning needn't assume every unmeasured neighbour is 10 cm tall.
        if o.height is None and o.ray is not None:
            c = triangulate(o.ray, pixel_ray(ctx.pixel_to_table, *px, table))
            if c is not None and 0.004 < c.point[2] - table < MAX_TRI_MID_M:
                o.est_height = round(2 * (float(c.point[2]) - table), 3)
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
def _neighbours(ctx: "SkillContext", *exclude: SceneObject | None) -> list[tuple[float, float, float, float]]:
    """(x, y, radius, top z) of every other object on the table (unmeasured
    heights assumed tall)."""
    skip = {o.id for o in exclude if o is not None}
    table = _table(ctx)
    return [(o.x, o.y, o.width / 2 if o.width else DEFAULT_NEIGHBOUR_R_M,
             table + (o.height or o.est_height or DEFAULT_NEIGHBOUR_H_M)) for o in ctx.scene.all()
            if o.id not in skip and o.status in ("on_table", "placed")]


def _look_from_above(ctx: "SkillContext", obj: SceneObject, x: float, y: float,
                     skip_label: str | None = None, widths: list | None = None):
    """Before going anywhere near the object, look at it from high above it
    (clear of anything on the table) and triangulate with the scan's view: its
    real centre and height. Returns (x, y, height) or None."""
    table = _table(ctx)
    r = math.hypot(x, y)
    c = None
    # Straight above first; close to the base those points are out of reach, so
    # then from further out, looking back in (the camera's view is wide enough).
    for out in LOOK_OUTWARD_M:
        lx, ly = x * (r + out) / r, y * (r + out) / r
        if not any(ctx.controller.move_tool(lx, ly, table + z, pitch_deg=None, tool="grasp").ok
                   for z in LOOK_HEIGHTS_M):
            continue
        _xy, ray = _look_around(ctx, obj, x, y, table + PROBE_ABOVE_TABLE_M, skip_label, widths)
        if (c := triangulate(obj.ray, ray)) is not None:
            break
    if c is None or not 0.004 < c.point[2] - table < MAX_TRI_MID_M:
        return None
    log.info("%s from above: (%.3f, %.3f), about %.0f mm tall (views %.0f deg apart, %.1f mm gap)",
             obj.label, c.point[0], c.point[1], 2000 * (c.point[2] - table), c.angle_deg, c.gap_m * 1000)
    return float(c.point[0]), float(c.point[1]), 2 * (float(c.point[2]) - table)


def pick(ctx: "SkillContext", obj: SceneObject) -> SkillResult:
    g, table = ctx.cfg.gripper, _table(ctx)
    x, y = obj.x, obj.y
    # 0. Safe first look: its height decides how high the hover must be, so the
    #    fingertips don't clip a tall object on the way in (they knocked over a
    #    9 cm can and froze the arm on an elbow overload: 2026-11-30).
    # Only the HEIGHT is used: re-aiming at the triangulated centre made cup grasps
    # worse (the grasp offsets are tuned on the old position flow, see HANDOFF).
    # A can or cup may be gripped from the side, which brings the wrist in low on
    # the base side where the close-up camera can't see: know the whole table
    # first (and the scan's views let the look from above measure the neighbours).
    if side_grasp.might_side_grasp(obj.label) and side_grasp.survey_stale(ctx):
        _look(ctx, ALL_OBJECTS)
        x, y = obj.x, obj.y
    est_h = None
    if (seen := _look_from_above(ctx, obj, x, y)) is not None:
        est_h = seen[2]
    if est_h is not None:
        clear = table + est_h + _fingers(ctx).tip_below_grasp + HOVER_MARGIN_M
        ap = Approach.plan(ctx, x, y, table + PROBE_ABOVE_TABLE_M, hover_z=max(HOVER_Z_M, clear),
                           min_hover_z=clear, avoid=_neighbours(ctx, obj))
        if ap is None:
            return SkillResult(False, f"the {obj.label} is about {est_h * 100:.0f} cm tall and I can't get above "
                                      f"it safely from here; ask the user to move it closer to the middle of "
                                      f"the table, then rescan", {"height_m": round(est_h, 3)})
    else:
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
    nb = _neighbours(ctx, obj)
    ap.limits = (*ap.limits[:2], nb)
    ap.choose_roll(nb)
    ap.adapt()                  # the closer look moved the target out of reach at this pitch: re-plan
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
    if xy := _relocate(ctx, obj, x, y, (top + table) / 2, measure=widths, measure_z=top):
        if math.hypot(xy[0] - x, xy[1] - y) > 0.004:
            x, y = xy
    width = widths[0] if widths else DEFAULT_WIDTH_M
    height = top - table
    if math.hypot(x, y) > ctx.cfg.workspace.max_pick_radius_m:      # exact now that the height is known
        ap.move(ap.hover())
        return too_far(obj, math.hypot(x, y), ctx.cfg.workspace.max_pick_radius_m)
    # Upright cylinders (cans, cups...): grip the middle from the side if the arm
    # can get there without the fingers touching anything (side_grasp.py).
    if side_grasp.looks_cylindrical(obj.label, height, width):
        side = side_grasp.pick(ctx, obj, x, y, top, width)
        if side is not None:
            return side
    z_grasp = max(top - min(0.5 * height, MAX_GRASP_DEPTH_M), table + _fingers(ctx).table_clear)
    ap.retarget(x, y, z_grasp)
    # Put the object just inside the FIXED finger, not mid-gap: the moving finger
    # swings in an arc, and a short swing meets the object's side instead of
    # pressing down on its top edge. Shift the grasp point along the closing axis.
    want_x = _fingers(ctx).fixed_inner_x + width / 2 + FINGER_GAP_M
    shift = GRASP_IN_GRIPPER[0] - want_x
    if shift <= 0.001:
        shift, want_x = 0.0, GRASP_IN_GRIPPER[0]

    def shift_in(a: Approach) -> None:
        if shift:
            try:
                a.target = a.target + a.closing_axis() * shift
            except Exception:  # noqa: BLE001 - unreachable at this pitch/roll: adapt() rejects it
                pass

    # The lower, shifted grasp point can fall outside the reach at the pitch
    # chosen for the probe point: re-plan (hover kept clear of the measured top).
    hz, min_hz, nb = ap.limits
    ap.limits = (hz, max(min_hz or 0.0, top + _fingers(ctx).tip_below_grasp + HOVER_MARGIN_M), nb)
    if not ap.adapt(prepare=shift_in, also=(lambda a: a.back(CLEAR_M),)):
        shift_in(ap)            # nothing reaches: keep the old plan, the move reports why
    # Open only as wide as this object needs: less swing, softer contact.
    opening = _opening_for(ctx, want_x + width / 2)
    log.info("%s: %.0f mm wide, jaw opened to %.0f deg", obj.label, width * 1000, opening)
    if opening < g.pregrasp_deg:
        ctx.controller.set_gripper(opening)

    # 4. Approach along the line: back to its hover first (the ToF reading may
    #    have been taken from a point slid sideways, and cutting straight from
    #    there to below the object's top swept a Fin-Ray fin through the 9 cm can,
    #    2026-11-30), then fast to just short of the object, then slow and guarded.
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"pick failed lining up on the {obj.label}: {err}")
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
    if _gripper_deg(ctx) > opening - min(20.0, 0.4 * opening):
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
    obj.grasp = {"style": "top", "pitch": ap.pitch, "roll": ap.roll,
                 "offset": _held_offset(ctx, height, -shift)}
    return SkillResult(True, f"holding {obj.id} ({obj.label})",
                       {"height_m": obj.height, "width_m": round(width, 3), "gripper_deg": round(_gripper_deg(ctx), 1),
                        "approach_pitch": ap.pitch, "wrist_roll": ap.roll})


def _held_offset(ctx: "SkillContext", height: float, lateral: float) -> tuple[float, float]:
    """Where the held object's centre sits in the gripper: (along the closing axis,
    along the approach axis) from the grasp point, in metres.

    Sideways it is where pick put it: just inside the fixed finger, `lateral` from
    the grasp point (1-2 cm). Along the axis the grip depth says ~0, but the
    object ends up lower once lifted (sim: 10-13 mm; it settles in the jaws), so
    measure it: the palm ToF looks down the axis at the object's top. Placing
    ON something small (a 5 cm cup top) needs both: aiming the grasp point
    instead of the object dropped blocks on the rim (stack eval 2026-12-07)."""
    axial = height / 2 - min(0.5 * height, MAX_GRASP_DEPTH_M)
    hit = _tof_hit(ctx)
    if hit is not None:
        g, a = (np.asarray(v, float) for v in ctx.controller.tool_pose("grasp"))
        top = float((hit - g) @ a)             # the object's top, along the axis from the grasp point
        if -height <= top <= HELD_TOP_MAX_M:   # else the beam missed it (narrow object) and saw the table
            axial = top + height / 2
    return round(lateral, 4), round(axial, 4)


def _aim_held(ap: "Approach", centre: np.ndarray, offset: tuple[float, float]) -> None:
    """Set ap.target (the grasp point) so the held object's centre ends up at `centre`."""
    lateral, axial = offset
    t = np.asarray(centre, float) - ap.a * axial
    if lateral:
        ap.target = t
        try:
            t = t - ap.closing_axis() * lateral
        except Exception:  # noqa: BLE001 - unreachable at this pitch/roll: adapt() rejects it
            pass
    ap.target = t


# ----------------------------------------------------------------- place
def place(ctx: "SkillContext", held: SceneObject, x: float, y: float, target: SceneObject | None,
          where: str) -> SkillResult:
    """Lower the held object onto (x, y): onto `target`'s top, or the table."""
    g, table = ctx.cfg.gripper, _table(ctx)
    held_h = held.height or 0.03
    offset = tuple((held.grasp or {}).get("offset") or (0.0, held_h / 2 - min(0.5 * held_h, MAX_GRASP_DEPTH_M)))
    hang = offset[1] + held_h / 2              # object bottom is about this far below the grasp point
    if target is not None and target.height is None and target.est_height is None:
        # How tall is it, and where exactly? A cup is 8 cm, not the 5 cm we'd assume,
        # and the scan puts tall things too far out: lowering onto a guess clipped
        # the can's rim and knocked it over (stack eval 2026-12-07). Two views tell.
        widths: list = []
        if (seen := _look_from_above(ctx, target, x, y, skip_label=held.label, widths=widths)) is not None:
            x, y = seen[0], seen[1]
            target.est_height = round(seen[2], 3)
            if widths:          # from above: its footprint (the scan's oblique box also has its sides)
                target.width = round(widths[-1], 3)
    surface = table + (target.height or target.est_height or DEFAULT_TARGET_H_M) if target is not None else table
    z_release = surface + hang + 0.015                        # let go ~1.5 cm above the surface
    centre_z = surface + held_h / 2 + 0.015                   # ...i.e. the object's centre here
    z_travel = max(HOVER_Z_M, z_release + 0.05)

    if (held.grasp or {}).get("style") == "side":
        res = side_grasp.place(ctx, held, x, y, target, where, surface)
        if isinstance(res, SkillResult):
            return res
        return _check_landed(ctx, held, x, y, target, where, surface, held_h, ap=None)
    avoid = _neighbours(ctx, held, target)
    ap = None
    for dx, dy in _place_nudges(x, y, target):
        # the centre at any pitch (as always); off-centre only from steeply above
        steep = None if (dx, dy) == (0.0, 0.0) else PLACE_STEEP_PITCHES
        if ap := Approach.plan(ctx, x + dx, y + dy, z_release, hover_z=z_travel,
                               min_hover_z=z_release + 0.04, avoid=avoid, pitches=steep):
            c = np.array([x + dx, y + dy, centre_z])
            if not ap.adapt(prepare=lambda a, c=c: _aim_held(a, c, offset)):
                ap = None
                continue
            if dx or dy:
                log.info("placing %.0f mm off the centre of %s: the centre is out of reach",
                         math.hypot(dx, dy) * 1000, where)
            break
    if ap is None and target is not None:
        # Near the base the tilted line's hover is out of reach: come straight down.
        if ap := Approach.plan(ctx, x, y, z_release, hover_z=z_travel, min_hover_z=z_release + 0.04,
                               avoid=avoid, vertical=True):
            c = np.array([x, y, centre_z])
            if ap.adapt(prepare=lambda a, c=c: _aim_held(a, c, offset)):
                log.info("placing on %s from straight above at pitch %.0f", where, ap.pitch)
            else:
                ap = None
    if ap is None:
        return SkillResult(False, f"place failed: no reachable approach to {where}")
    _carry_over(ctx, ap, avoid, max(hang, _fingers(ctx).tip_below_grasp))
    if err := ap.move(ap.hover()):
        return SkillResult(False, f"place failed: can't get above {where}: {err}")
    # Check the grip HERE, still in the air: lower down the ToF could see the target.
    if not _holding(ctx, lifted=True):
        return SkillResult(False, f"lost the {held.label} on the way to {where}")
    if target is not None:
        # Re-locate the target from close up (its scan position can be a few cm off).
        # Coarse-to-fine: look, re-aim, look again from there, until a look moves
        # it by no more than PLACE_ALIGN_TOL_M (one look left cm-level misses).
        mid = table + (target.height or target.est_height or DEFAULT_TARGET_H_M) / 2
        tx, ty = x, y                       # best estimate of the target (x, y = where we aim)
        for _look in range(PLACE_ALIGN_LOOKS):
            xy = _relocate(ctx, target, tx, ty, mid)
            if xy is None or math.hypot(xy[0] - tx, xy[1] - ty) <= PLACE_ALIGN_TOL_M:
                break
            tx, ty = xy
            if ap.pitch not in PLACE_STEEP_PITCHES:
                # (planned shallow for the centre: keep that pitch)
                ap.pitches = (ap.pitch,)
            else:
                ap.pitches = PLACE_STEEP_PITCHES
            for dx, dy in _place_nudges(tx, ty, target):
                c = np.array([tx + dx, ty + dy, centre_z])
                if ap.adapt(prepare=lambda a, c=c: _aim_held(a, c, offset)):
                    x, y = tx + dx, ty + dy
                    break
            else:
                x, y = tx, ty
                _aim_held(ap, np.array([x, y, centre_z]), offset)   # nothing reaches: the move below says why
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
    if target is not None:
        # Straight up first: backing out along a tilted line also moves sideways,
        # and the open fins dragged the cup (and the block on it) off its spot.
        _rise(ctx, None, RELEASE_LIFT_M)
    ap.move(ap.hover())
    if target is not None:
        # Back off up the line until the fingertips clear the new, taller stack:
        # from the low hover the next move (home) swept the jaw through a block
        # just put on a cup (stack eval 2026-12-07).
        clear = surface + held_h + _fingers(ctx).tip_below_grasp + STACK_CLEAR_M
        q = ctx.controller.joint_positions()
        from ..arm.kinematics import fk
        z_now = float(fk([q[n] for n in ARM_JOINTS], "grasp", ctx.controller.kin.tools)[0][2])
        if z_now < clear:
            for z in np.arange(clear, z_now, -0.01):
                if ap.move(ap.at_height(float(z))) is None or _rise(ctx, None, float(z) - z_now) is None:
                    break
    return _check_landed(ctx, held, x, y, target, where, surface, held_h, ap)


def _carry_over(ctx: "SkillContext", ap: Approach, avoid: list[tuple[float, float, float, float]],
                below: float) -> None:
    """Cross to above `ap`'s hover high enough that whatever hangs `below` the
    grasp point clears every object: straight up first, then across (any pitch,
    same roll). The joint-space move between two hovers dips nothing much, but a
    10-12 cm hover leaves a held block's bottom at 6-8 cm - lower than a cup.
    Best effort: as high as the arm reaches if it can't get all the way."""
    from ..arm.kinematics import fk
    table = _table(ctx)
    want = max([table + DEFAULT_NEIGHBOUR_H_M] + [top for *_, top in avoid]) + CARRY_CLEAR_M + below
    q = ctx.controller.joint_positions()
    z_now = float(fk([q[n] for n in ARM_JOINTS], "grasp", ctx.controller.kin.tools)[0][2])
    if min(z_now, ap.hover_z) >= want - 0.005:
        return
    for z in np.arange(want, z_now + 0.005, -0.02):
        if _rise(ctx, None, float(z) - z_now) is None:
            break
    hx, hy, _ = ap.hover()
    for z in np.arange(want, ap.hover_z + 0.005, -0.02):
        if ctx.controller.move_tool(hx, hy, float(z), pitch_deg=None, roll_deg=ap.roll, tool="grasp").ok:
            log.info("carried over at %.0f mm (wanted %.0f)", 1000 * z, 1000 * want)
            return


def _check_landed(ctx: "SkillContext", held: SceneObject, x: float, y: float, target: SceneObject | None,
                  where: str, surface: float, held_h: float, ap: "Approach | None") -> SkillResult:
    # Look where it landed before saying it's done: a released object can bounce
    # off a rim or tip and roll (eval: "placed" while the can lay 8-19 cm from the
    # bowl, 2026-11-30..12-02). Without a camera calibration we can't check.
    x0, y0 = x, y                                  # where we let go
    if ctx.pixel_to_table is not None:
        tol = max(PLACE_LAND_TOL_M, PLACE_LAND_FRAC * (target.width or 0.0)) if target is not None \
            else PLACE_LAND_TOL_M
        mid = surface + held_h / 2
        rays: list = []
        landed = _relocate(ctx, held, x, y, mid, search_m=PLACE_LOOK_M, rays=rays)
        if landed is None:
            # right under the jaw the fingers can hide it from the wrist camera:
            # back further up the line and look again
            for up in PLACE_RELOOK_UP_M:
                if not _rise(ctx, ap, up):
                    if landed := _relocate(ctx, held, x, y, mid, search_m=PLACE_LOOK_M, rays=rays):
                        break
        if landed is None:
            ctx.scene.set_status(held.id, "missing")
            return SkillResult(False, f"let go of the {held.label} over {where}, but I can't see it there "
                                      f"now (it may have fallen off); rescan")
        off = math.hypot(landed[0] - x, landed[1] - y)
        if off > tol:
            ctx.scene.set_status(held.id, "on_table", *landed)
            return SkillResult(False, f"let go of the {held.label} over {where}, but it ended up "
                                      f"{off * 100:.0f} cm away at ({landed[0]:.2f}, {landed[1]:.2f}); "
                                      f"rescan and try again", {"x": round(landed[0], 3), "y": round(landed[1], 3)})
        x, y = landed
    # On top of something: seen from above, a block that slid off and lies right
    # next to the target looks the same as one on it (4 "placed" that weren't in
    # the stack eval, 2026-12-07). The ToF tells the heights apart.
    # (At the RELEASE point: the camera's "landed" spot assumes it's at the top's
    # height, and a block that rolled off onto the table looked right there.)
    if target is not None:
        # 1. The ToF, if its beam is on the release spot. It can only CONFIRM: on a
        #    wide target (the bowl) the object may have slid a few cm and still be on it.
        on_top, tof_says = None, None
        hit = _tof_hit(ctx)
        if hit is not None and math.hypot(hit[0] - x0, hit[1] - y0) < PLACE_TOF_NEAR_M:
            tof_says = bool(hit[2] >= surface + PLACE_TOF_ON_FRAC * held_h)   # (np.bool_ is never "is False")
            on_top = True if tof_says else None
            log.info("ToF after release: top at %.0f mm, the %s's top is %.0f mm", 1000 * (hit[2] - _table(ctx)),
                     where, 1000 * (surface - _table(ctx)))
        if on_top is None:
            # 2. Look from the scan pose too; the two views give the object's real height.
            if ctx.pixel_to_table is not None and rays and rays[-1] is not None \
                    and ctx.controller.move_to_named("scan").ok:
                second: list = []
                _relocate(ctx, held, x, y, mid, search_m=PLACE_LOOK_M, rays=second)
                c = triangulate(rays[-1], second[0]) if second else None
                if c is None:
                    log.info("can't tell if the %s stayed on %s (seen again: %s)", held.label, where, bool(second))
                else:
                    on_top = float(c.point[2]) >= surface
                    log.info("two views after release: %s's middle at %.0f mm, the %s's top is %.0f mm",
                             held.label, 1000 * (c.point[2] - _table(ctx)), where, 1000 * (surface - _table(ctx)))
        wide = (target.width or 0.0) >= WIDE_TARGET_M
        if on_top is None and (tof_says is False and not wide):
            on_top = False                  # small top and nothing on it at the release spot
        if on_top is None and wide:
            on_top = True                   # (the camera's landing check above still applies)
        if on_top is False:
            ctx.scene.set_status(held.id, "missing")
            return SkillResult(False, f"let go of the {held.label} over {where}, but it isn't on top of it "
                                      f"(it slid or fell off); rescan")
        if on_top is None:
            # No evidence either way. Saying "done" when it fell off is the worse
            # mistake (the planner moves on); a rescan settles it.
            ctx.scene.set_status(held.id, "placed", x, y)
            return SkillResult(False, f"let go of the {held.label} over {where}, but I couldn't check that it "
                                      f"stayed on top; rescan to see where it is")
    ctx.scene.set_status(held.id, "placed", x, y)
    return SkillResult(True, f"placed {held.id} ({held.label}) on {where}")


def _rise(ctx: "SkillContext", ap: "Approach | None", up: float) -> str | None:
    """Move straight up by `up` (along the approach line if there is one)."""
    if ap is not None:
        return ap.move(ap.at_height(ap.hover_z + up))
    from ..arm.kinematics import fk_frames, pitch_of
    q = ctx.controller.joint_positions()
    qa = [q[n] for n in ARM_JOINTS]
    f = fk_frames(qa, ctx.controller.kin.tools)
    p, a = f["grasp"][:3, 3], -f["wrist_roll"][:3, 2]
    r = ctx.controller.move_tool(*(p + [0, 0, up]), pitch_deg=pitch_of(a), roll_deg=qa[4], tool="grasp")
    return None if r.ok else r.reason


def _place_nudges(x: float, y: float, target: SceneObject | None):
    """Offsets (dx, dy) to try for a release point, centre first. Onto a wide
    target (the bowl) anywhere near its middle will do, and its centre can be
    just out of reach near the base (eval 2026-11-30): also try a little further
    out, then a little further in, along the line from the base. Onto the table
    or a small target: the centre only."""
    yield 0.0, 0.0
    if target is None or not target.width:
        return
    room = min(PLACE_NUDGE_MAX_M, PLACE_NUDGE_FRAC * target.width / 2)
    r = math.hypot(x, y)
    if room < 0.005 or r < 1e-6:
        return
    ux, uy = x / r, y / r
    for d in (room / 2, room, -room / 2, -room):
        yield ux * d, uy * d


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

