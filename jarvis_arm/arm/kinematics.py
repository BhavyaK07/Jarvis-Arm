"""SO-101 kinematics: joint angles <-> where the gripper is.

Pure numpy (no MuJoCo), so it runs on the Pi. MuJoCo is only the answer key in
tests/test_kinematics.py. See notes/kinematics_guide.md for the maths.

Also: JointMap, the joint-degrees <-> servo-ticks conversion.

Conventions (same as the sim, see notes/sim_guide.md):
  base frame: +X forward, +Y robot's left, +Z up, origin at the base
  angles: degrees everywhere in the public API; 0 = middle of each joint's range
  "tip": the gripperframe point between the fingertips
  "approach": the direction the fingers point (gripper -Z axis)
  pitch: approach angle above horizontal; -90 = straight down, 0 = horizontal
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import JointCfg
from ..drivers.servo_bus import TICK_MAX, TICKS_PER_REV

DEG_PER_TICK = 360.0 / TICKS_PER_REV


class Unreachable(ValueError):
    """IK target outside the reachable workspace. Never scale - refuse."""


# ======================================================================
# Joint degrees <-> servo ticks
# ======================================================================
class JointMap:
    def __init__(self, joints: list[JointCfg]):
        self.joints = joints
        self.by_name = {j.name: j for j in joints}
        self.names = [j.name for j in joints]
        self.ids = [j.id for j in joints]

    def deg_to_ticks(self, name: str, deg: float) -> int:
        j = self.by_name[name]
        t = j.offset_ticks + j.sign * deg / DEG_PER_TICK
        return int(round(max(0, min(TICK_MAX, t))))

    def ticks_to_deg(self, name: str, ticks: int) -> float:
        j = self.by_name[name]
        return j.sign * (ticks - j.offset_ticks) * DEG_PER_TICK

    @staticmethod
    def dps_to_tick_speed(dps: float) -> int:
        """STS3215 goal-speed unit is ticks/s."""
        return max(1, int(round(dps / DEG_PER_TICK)))


# ======================================================================
# Geometry (from so101_new_calib_camera.xml, TheRobotStudio/SO-ARM100 @141aea7)
# ======================================================================
# Each joint lives in a body. Going from the parent body's frame to the child's:
#   1. translate by `pos` (metres, in the parent frame)
#   2. rotate by `quat` (w, x, y, z)
#   3. rotate by the joint angle about the child's local Z axis
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LINKS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("shoulder_pan", (0.0388353, -8.97657e-09, 0.0624), (3.56167e-16, 1.22818e-15, -1.0, -4.14635e-16)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
    ("elbow_flex", (-0.11257, -0.028, 1.73763e-16),
     (0.7071067811865475, -5.986128147598917e-17, -2.5805092014641316e-17, 0.7071067811865475)),
    ("wrist_flex", (-0.1349, 0.0052, 3.62355e-17),
     (0.7071067811865475, 9.587217033245734e-16, -7.513127675070513e-16, -0.7071067811865475)),
    ("wrist_roll", (5.55112e-17, -0.0611, 0.0181),
     (0.017209108230571014, -0.017209108230571014, 0.7068973380865913, 0.7068973380865913)),
)
# Fixed points on the gripper body (after wrist_roll). The jaws close along +X:
# the fixed jaw's tip is at x ~ -0.010, the moving jaw swings in from +X.
TIP_IN_GRIPPER = (-0.0079, -0.000218121, -0.0981274)     # gripperframe site = fixed-jaw tip
# Where an object's centre should be when the jaws close: 3 cm in from the fixed
# finger's inner face (x = -0.011), so objects up to ~5 cm wide clear that finger
# on the way down, and 1.5 cm up from the fingertips. Measured from the SO-101
# jaw meshes in sim; RE-MEASURE for the Fin-Ray gripper.
GRASP_IN_GRIPPER = (0.020, 0.0, -0.088)
# VL53L1X on the palm, beam along the approach axis. Stock: centred over the grasp
# point. Fin-Ray: the plate of cad/cam_tof_mount.py, under the gripper servo and
# nearer the fixed finger (Fin-Ray grasps sit at x ~ 0..4 mm, so a beam at x = 20 mm
# misses a 3 cm block); origin = the plate's underside.
TOF_BY_FINGERS = {"stock": (0.020, 0.0, -0.030), "finray": (-0.002, 0.0, -0.0424)}
TOF_IN_GRIPPER = TOF_BY_FINGERS["stock"]
TOOLS = {"tip": TIP_IN_GRIPPER, "grasp": GRASP_IN_GRIPPER, "tof": TOF_IN_GRIPPER}


def tools_for(fingers: str = "stock") -> dict[str, tuple[float, float, float]]:
    """Tool points for a finger type (only the ToF moves)."""
    return {**TOOLS, "tof": TOF_BY_FINGERS[fingers]}
# Wrist camera lens in the gripper frame. Matches the 32x32 hex-nut mount in the
# MJCF; MEASURE THIS on the real arm (camera calibration milestone).
CAMERA_IN_GRIPPER = (0.0025, 0.067, -0.021)
# MuJoCo cameras look along -Z with +Y up; OpenCV looks along +Z with +Y down.
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def quat_to_R(q: Sequence[float]) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def transform(R: np.ndarray | None = None, p: Sequence[float] = (0, 0, 0)) -> np.ndarray:
    """4x4 homogeneous transform: rotation R, then translation p."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# Precompute each link's fixed part: translate(pos) @ rotate(quat).
_FIXED = [transform(quat_to_R(q), p) for _, p, q in LINKS]


def fk_frames(q_deg: Sequence[float], tools: dict | None = None) -> dict[str, np.ndarray]:
    """Forward kinematics: the 4x4 pose of every frame, in the base frame.

    q_deg: the 5 arm joint angles in ARM_JOINTS order (degrees).
    Keys: each joint name (frame of the body that joint moves), the tool points
    "tip" / "grasp" / "tof", and "camera" (OpenCV axes)."""
    if len(q_deg) != 5:
        raise ValueError(f"expected 5 arm joint angles, got {len(q_deg)}")
    T = np.eye(4)
    frames = {}
    for (name, _, _), fixed, deg in zip(LINKS, _FIXED, q_deg):
        T = T @ fixed @ transform(rot_z(math.radians(deg)))
        frames[name] = T
    gripper = T
    for tool, offset in (tools or TOOLS).items():
        frames[tool] = gripper @ transform(None, offset)
    frames["camera"] = gripper @ transform(_MJ_TO_CV, CAMERA_IN_GRIPPER)
    return frames


def fk(q_deg: Sequence[float], tool: str = "tip", tools: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(tool point position xyz, approach unit vector) for 5 arm joint angles.
    tool: "tip" (fixed-jaw tip), "grasp" (centre between the jaws) or "tof"."""
    g = fk_frames(q_deg, tools)
    return g[tool][:3, 3].copy(), -g["wrist_roll"][:3, 2].copy()


def pitch_of(approach: np.ndarray) -> float:
    """Approach angle above horizontal in degrees (-90 = pointing straight down)."""
    return math.degrees(math.asin(max(-1.0, min(1.0, approach[2]))))


# ======================================================================
# Inverse kinematics
# ======================================================================
@dataclass
class IKSolution:
    q_deg: list[float]          # 5 arm joints, ARM_JOINTS order
    pos_err_m: float
    ang_err_deg: float          # pitch error (180 if the fingers point back at the base)
    iterations: int


class Kinematics:
    """FK/IK with this arm's joint limits.

    IK target = tip position (x, y, z) + approach pitch + wrist roll. A 5-joint
    arm can't hit an arbitrary 6-D pose: the approach direction must lie (almost)
    in the vertical plane through the base, so we ask for pitch only."""

    POS_TOL_M = 1e-3            # success: tip within 1 mm ...
    ANG_TOL_DEG = 2.0           # ... and approach within 2 degrees
    ORIENT_WEIGHT_M = 0.05      # 1 rad of approach error "costs" like 5 cm of position error

    def __init__(self, joints: list[JointCfg], fingers: str = "stock"):
        self.tools = tools_for(fingers)
        by = {j.name: j for j in joints}
        missing = [n for n in ARM_JOINTS if n not in by]
        if missing:
            raise ValueError(f"config is missing joints {missing}")
        self.lo = np.array([by[n].min_deg for n in ARM_JOINTS])
        self.hi = np.array([by[n].max_deg for n in ARM_JOINTS])

    # ------------------------------------------------------------------ FK
    def fk(self, q_deg: Sequence[float], tool: str = "tip") -> tuple[np.ndarray, np.ndarray]:
        return fk(q_deg, tool, self.tools)

    @staticmethod
    def camera_pose(q_deg: Sequence[float]) -> np.ndarray:
        """4x4 wrist-camera pose (OpenCV axes) in the base frame."""
        return fk_frames(q_deg)["camera"]

    def within_limits(self, q_deg: Sequence[float]) -> bool:
        q = np.asarray(q_deg, float)
        return bool(np.all(q >= self.lo - 1e-6) and np.all(q <= self.hi + 1e-6))

    # ------------------------------------------------------------------ IK
    @staticmethod
    def wanted_approach(a: np.ndarray, x: float, y: float, pitch: float) -> np.ndarray:
        """The approach we want, given the one we have: same heading (azimuth) as
        `a`, but tilted to `pitch` (radians). Only pitch is constrained - the SO-101's
        links are offset sideways, so its tilt plane isn't exactly through the base
        centre. If `a` points back toward the base, use the outward heading instead."""
        az = math.atan2(a[1], a[0]) if a[0] * x + a[1] * y >= 0 else math.atan2(y, x)
        return np.array([math.cos(pitch) * math.cos(az), math.cos(pitch) * math.sin(az), math.sin(pitch)])

    def ik(self, x: float, y: float, z: float, pitch_deg: float = -90.0, roll_deg: float = 0.0,
           seed_deg: Sequence[float] | None = None, max_iter: int = 100, tool: str = "tip") -> IKSolution:
        """Joint angles that put the `tool` point at (x, y, z) with the given approach
        pitch and wrist roll. Raises Unreachable instead of returning a 'close enough' pose."""
        if not self.lo[4] <= roll_deg <= self.hi[4]:
            raise Unreachable(f"wrist roll {roll_deg:.0f} deg outside [{self.lo[4]:.0f}, {self.hi[4]:.0f}]")
        target_p = np.array([x, y, z], float)
        pitch = math.radians(pitch_deg)

        # Try the current pose first (least motion), then a few typical shapes.
        pan_guess = -math.degrees(math.atan2(y, x))   # +pan turns toward -Y
        seeds = [] if seed_deg is None else [list(seed_deg[:4])]
        seeds += [[pan_guess, s, e, w] for s, e, w in
                  ((-25, 5, 85), (0, 0, 60), (-50, 50, 60), (30, -30, 60), (0, 40, 40), (-60, 80, 0))]
        valid: list[IKSolution] = []
        closest: IKSolution | None = None
        for seed in seeds:
            sol = self._solve(np.clip(seed, self.lo[:4], self.hi[:4]), roll_deg, target_p, pitch, max_iter, tool)
            if sol.pos_err_m <= self.POS_TOL_M and sol.ang_err_deg <= self.ANG_TOL_DEG:
                if seed_deg is None:
                    return sol
                valid.append(sol)
            elif closest is None or sol.pos_err_m < closest.pos_err_m:
                closest = sol
        if valid:
            # several elbow/wrist shapes can reach the same point: take the least motion
            here = np.asarray(seed_deg, float)
            return min(valid, key=lambda s: float(np.abs(np.array(s.q_deg) - here).sum()))
        raise Unreachable(
            f"no joint angles reach ({x:.3f}, {y:.3f}, {z:.3f}) at pitch {pitch_deg:.0f} deg within limits; "
            f"closest attempt was {closest.pos_err_m * 1000:.0f} mm / {closest.ang_err_deg:.0f} deg off")

    # Steepest first: straight-down grasps are the most forgiving, but the SO-101
    # can only point straight down within ~28 cm of the base and ~8 cm above the
    # table (wrist_flex runs out). See the reachability map in the kinematics guide.
    PITCH_LADDER = (-90.0, -80.0, -70.0, -60.0, -50.0, -45.0)

    def ik_steepest(self, x: float, y: float, z: float, roll_deg: float = 0.0,
                    seed_deg: Sequence[float] | None = None,
                    pitches: Sequence[float] = PITCH_LADDER, tool: str = "tip") -> tuple[IKSolution, float]:
        """IK with the steepest reachable approach pitch. Returns (solution, pitch)."""
        last: Unreachable | None = None
        for p in pitches:
            try:
                return self.ik(x, y, z, p, roll_deg, seed_deg, tool=tool), p
            except Unreachable as e:
                last = e
        raise Unreachable(f"({x:.3f}, {y:.3f}, {z:.3f}) unreachable at any pitch in {list(pitches)}: {last}")

    def _residual(self, q4: np.ndarray, roll: float, target_p: np.ndarray, pitch: float,
                  tool: str = "tip") -> np.ndarray:
        """6 numbers that are all zero exactly when the pose is right:
        3 for tool position error (m), 3 for approach direction error (weighted)."""
        p, a = fk([*q4, roll], tool, self.tools)
        want = self.wanted_approach(a, target_p[0], target_p[1], pitch)
        return np.concatenate([p - target_p, self.ORIENT_WEIGHT_M * (a - want)])

    def _solve(self, q4: np.ndarray, roll: float, target_p: np.ndarray, pitch: float,
               max_iter: int, tool: str = "tip") -> IKSolution:
        """Damped least squares (Levenberg-Marquardt) on the 4 pitch-plane joints.

        Repeatedly: linearise FK around q (numerical Jacobian J), solve
        (J^T J + lambda I) dq = -J^T r for a small step, clamp to joint limits.
        lambda grows when a step makes things worse, shrinks when it helps."""
        q = np.radians(q4.astype(float))
        lo, hi = np.radians(self.lo[:4]), np.radians(self.hi[:4])
        lam, h = 1e-3, 1e-6
        r = self._residual(np.degrees(q), roll, target_p, pitch, tool)
        it = 0
        for it in range(1, max_iter + 1):
            J = np.empty((6, 4))
            for k in range(4):
                dq = np.zeros(4)
                dq[k] = h
                J[:, k] = (self._residual(np.degrees(q + dq), roll, target_p, pitch, tool) - r) / h
            g = J.T @ r
            step = np.linalg.solve(J.T @ J + lam * np.eye(4), -g)
            q_new = np.clip(q + step, lo, hi)
            r_new = self._residual(np.degrees(q_new), roll, target_p, pitch, tool)
            if r_new @ r_new < r @ r:
                q, r, lam = q_new, r_new, max(lam / 3, 1e-9)
            else:
                lam *= 5
            if np.linalg.norm(r[:3]) < 1e-5 and np.linalg.norm(r[3:]) < 1e-5 or lam > 1e6:
                break
        q_deg = [*np.degrees(q).tolist(), roll]
        p, a = fk(q_deg, tool, self.tools)
        outward = a[0] * target_p[0] + a[1] * target_p[1] >= -1e-6 or abs(a[2]) > 0.999
        ang = abs(pitch_of(a) - math.degrees(pitch)) if outward else 180.0
        return IKSolution(q_deg, float(np.linalg.norm(p - target_p)), ang, it)
