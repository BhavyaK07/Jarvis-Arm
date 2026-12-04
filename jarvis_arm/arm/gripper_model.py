"""Where the wrist, gripper and fingers ARE, so planning can keep them off things.

The old planner knew the fingers as a handful of numbers (how far the tips hang
below the grasp point, six points on the moving finger's closing arc). That
missed most of the hardware: the Fin-Ray fins are 24 mm deep triangles, the
moving fin sticks out ~10 cm sideways at the pre-grasp opening, and the camera
mount hangs 7 cm off the side of the gripper. Those are what bumped objects.

This model is a point cloud of the real surfaces (the same meshes and fin boxes
the MuJoCo sim uses), one set per rigid part:
    "wrist"   - wrist link            (moves with fk_frames(...)["wrist_flex"])
    "gripper" - housing, fixed finger/fin, camera mount + camera ("wrist_roll")
    "jaw"     - moving jaw + its finger/fin (the jaw hinge, at any opening)
Point spacing is ~POINT_SPACING_M, so a clearance check with a margin of a few
mm can't let an obstacle slip between points.

The point sets are generated from the sim model once (`python -m
jarvis_arm.arm.gripper_model` regenerates them) and stored next to this file, so
the Pi needs no MuJoCo. tests/test_gripper_model.py checks they still match the sim.
Obstacles are the table plane and vertical cylinders (x, y, radius, z_top), which
is how the scene knows objects: a position, a width and (once measured) a height.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .kinematics import fk_frames, rot_z, transform

POINT_SPACING_M = 0.004
DATA_DIR = Path(__file__).parent
PARTS = ("lower_arm", "wrist", "gripper", "jaw")
FRAME_OF = {"lower_arm": "elbow_flex", "wrist": "wrist_flex", "gripper": "wrist_roll"}   # fk_frames key per part
SELF_STEP_DEG = 2.0       # resolution of the forearm/shoulder clearance table
UPPER_SPACING_M = 0.008   # coarse point sets for the upper arm vs wrist/gripper check
# Nearest-point gaps at UPPER_SPACING_M read 3-5 mm wider than the true surface
# gap (checked against mj_geomDistance at the poses that overloaded): subtract this.
UPPER_SLACK_M = 0.006


def _data_path(fingers: str) -> Path:
    return DATA_DIR / f"gripper_points_{fingers}.npz"


@dataclass(frozen=True)
class Obstacle:
    """A vertical cylinder standing on the table (objects are known this way)."""
    x: float
    y: float
    r: float
    z_top: float
    label: str = ""


class GripperModel:
    def __init__(self, points: dict[str, np.ndarray], T_jaw0: np.ndarray, part_names: dict[str, np.ndarray],
                 self_grid: np.ndarray | None = None, self_axes: tuple[np.ndarray, np.ndarray] | None = None,
                 upper_arm: np.ndarray | None = None):
        self.points = points            # part -> (N, 3) in the part's frame
        self.T_jaw0 = T_jaw0            # jaw body in the gripper frame at opening 0
        self.part_names = part_names    # part -> (N,) sub-part name per point (for messages)
        # Forearm vs shoulder bracket: with the shoulder low and the elbow folded
        # past ~88 deg the forearm runs into the shoulder (elbow overloads, sim
        # 2026-12-03). Depends only on shoulder_lift and elbow_flex: a table.
        self.self_grid, self.self_axes = self_grid, self_axes
        # Upper arm (in the shoulder_lift frame): with the elbow bent ~50 deg and the
        # wrist flexed past ~80 deg at roll +-90 the camera mount hits it (elbow and
        # wrist_flex overloads, stock trials 4/9/10, sim 2026-12-03). Depends on three
        # joints, so checked from points rather than a table.
        self.upper_arm = upper_arm
        self._coarse: dict[str, np.ndarray] = {}

    def self_clearance(self, q_arm: Sequence[float]) -> float:
        """Smallest gap (m) between the arm's own links at these joint angles:
        forearm vs shoulder bracket, and wrist/gripper/camera vs upper arm."""
        gap = math.inf
        if self.self_grid is not None:
            lift_ax, elbow_ax = self.self_axes
            i = int(np.clip(round((q_arm[1] - lift_ax[0]) / SELF_STEP_DEG), 0, len(lift_ax) - 1))
            j = int(np.clip(round((q_arm[2] - elbow_ax[0]) / SELF_STEP_DEG), 0, len(elbow_ax) - 1))
            # the worst of the neighbouring cells: never optimistic between grid points
            gap = float(self.self_grid[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].min())
        if self.upper_arm is not None:
            gap = min(gap, self._upper_gap(q_arm))
        return gap

    def _upper_gap(self, q_arm: Sequence[float]) -> float:
        f = fk_frames(q_arm)
        Tu_inv = np.linalg.inv(f["shoulder_lift"])
        U = self.upper_arm
        lo, hi = U.min(0) - 0.05, U.max(0) + 0.05
        best = math.inf
        for part in ("wrist", "gripper"):
            if part not in self._coarse:
                self._coarse[part] = _voxel_down(self.points[part], UPPER_SPACING_M)
            T = Tu_inv @ f[FRAME_OF[part]]
            X = self._coarse[part] @ T[:3, :3].T + T[:3, 3]
            X = X[np.all((X > lo) & (X < hi), axis=1)]           # only points near the upper arm
            if len(X):
                best = min(best, float(np.sqrt(((X[:, None, :] - U[None]) ** 2).sum(-1)).min()))
        return best - UPPER_SLACK_M

    @classmethod
    @lru_cache(maxsize=None)
    def load(cls, fingers: str) -> "GripperModel":
        z = np.load(_data_path(fingers), allow_pickle=False)
        pts = {p: z[f"pts_{p}"] for p in PARTS}
        names = {p: z[f"names_{p}"] for p in PARTS}
        return cls(pts, z["T_jaw0"], names, z["self_grid"], (z["self_lift"], z["self_elbow"]), z["upper_arm"])

    def jaw_pose(self, jaw_deg: float) -> np.ndarray:
        """Moving-jaw body in the gripper frame at this opening (hinge = jaw body z)."""
        return self.T_jaw0 @ transform(rot_z(math.radians(jaw_deg)))

    def world_points(self, q_arm: Sequence[float], jaw_deg: float,
                     parts: Sequence[str] = PARTS) -> tuple[np.ndarray, np.ndarray]:
        """All model points in the base frame for these joint angles: (N, 3)
        points and (N,) names of what each point belongs to."""
        f = fk_frames(q_arm)
        out, names = [], []
        for p in parts:
            T = f["wrist_roll"] @ self.jaw_pose(jaw_deg) if p == "jaw" else f[FRAME_OF[p]]
            P = self.points[p]
            out.append(P @ T[:3, :3].T + T[:3, 3])
            names.append(self.part_names[p])
        return np.vstack(out), np.concatenate(names)


@dataclass(frozen=True)
class Clearance:
    dist_m: float          # smallest gap (negative = overlapping)
    part: str              # which bit of the robot
    what: str              # what it comes closest to ("table" or an obstacle label)

    def __bool__(self) -> bool:          # truthy = something to report
        return True


def clearance(points: np.ndarray, names: np.ndarray, obstacles: Sequence[Obstacle],
              table_z: float | None) -> Clearance:
    """Smallest distance from the robot points to the table plane and the obstacles."""
    best = Clearance(math.inf, "", "")
    if table_z is not None and len(points):
        dz = points[:, 2] - table_z
        i = int(np.argmin(dz))
        best = Clearance(float(dz[i]), str(names[i]), "table")
    for o in obstacles:
        radial = np.hypot(points[:, 0] - o.x, points[:, 1] - o.y) - o.r
        above = points[:, 2] - o.z_top
        # distance to a solid cylinder: outside radially and/or above the top
        d = np.where(above > 0, np.where(radial > 0, np.hypot(radial, above), above),
                     np.where(radial > 0, radial, np.maximum(radial, above)))
        i = int(np.argmin(d))
        if d[i] < best.dist_m:
            best = Clearance(float(d[i]), str(names[i]), o.label)
    return best


def joint_path(q_from: Sequence[float], q_to: Sequence[float], step_deg: float = 3.0) -> np.ndarray:
    """Poses along a move as the controller makes it: every joint at the SAME
    speed (deg/s), so joints with short moves finish first - the path bends,
    it is not a straight line in joint space. (K, 5) poses, ends included."""
    a, b = np.asarray(q_from, float), np.asarray(q_to, float)
    delta = b - a
    span = float(np.abs(delta).max())
    steps = max(2, int(math.ceil(span / step_deg)) + 1)
    s = np.linspace(0.0, span, steps)[:, None]
    return a + np.sign(delta) * np.minimum(np.abs(delta), s)


def path_clearance(model: GripperModel, q_from: Sequence[float], q_to: Sequence[float], jaw_deg: float,
                   obstacles: Sequence[Obstacle], table_z: float | None,
                   parts: Sequence[str] = PARTS) -> Clearance:
    """Worst clearance along a move from q_from to q_to (see joint_path)."""
    worst = Clearance(math.inf, "", "")
    for q in joint_path(q_from, q_to):
        pts, names = model.world_points(q, jaw_deg, parts)
        c = clearance(pts, names, obstacles, table_z)
        if c.dist_m < worst.dist_m:
            worst = c
    return worst


# ---------------------------------------------------------------- generation (needs MuJoCo)
def _surface_samples(half: np.ndarray, spacing: float) -> np.ndarray:
    """Points on the surface of a box with these half sizes (centred, axis-aligned)."""
    axes = [np.linspace(-h, h, max(2, int(math.ceil(2 * h / spacing)) + 1)) for h in half]
    pts = []
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        u, v = np.meshgrid(axes[i], axes[j], indexing="ij")
        for s in (-half[k], half[k]):
            p = np.zeros((u.size, 3))
            p[:, i], p[:, j], p[:, k] = u.ravel(), v.ravel(), s
            pts.append(p)
    return np.unique(np.round(np.vstack(pts), 5), axis=0)


def _voxel_down(p: np.ndarray, spacing: float) -> np.ndarray:
    keys = np.floor(p / spacing).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[np.sort(idx)]


def extract(fingers: str, spacing: float = POINT_SPACING_M) -> dict[str, np.ndarray]:
    """Build the point sets from the sim model (visual meshes = the real part shapes,
    plus the fin/pad boxes), each in its part's frame."""
    import mujoco

    from ..config import load_config
    from ..drivers.sim import build_model
    from .kinematics import ARM_JOINTS

    cfg = load_config()
    cfg.gripper.fingers = fingers
    m = build_model(cfg)
    d = mujoco.MjData(m)
    for j in (*ARM_JOINTS, "gripper"):           # arm and jaw at 0; fins at rest (qpos0)
        d.qpos[m.joint(j).qposadr[0]] = 0.0
    mujoco.mj_forward(m, d)
    part_body = {"lower_arm": m.joint(ARM_JOINTS[2]).id, "wrist": m.joint(ARM_JOINTS[3]).id,
                 "gripper": m.joint(ARM_JOINTS[4]).id, "jaw": m.joint("gripper").id}
    part_body = {p: int(m.jnt_bodyid[j]) for p, j in part_body.items()}

    def part_of(b: int) -> str | None:           # nearest ancestor that is a part root
        while b > 0:
            for p, pb in part_body.items():
                if b == pb:
                    return p
            b = int(m.body_parentid[b])
        return None

    pts = {p: [] for p in PARTS}
    names = {p: [] for p in PARTS}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        part = part_of(b)
        if part is None:
            continue
        mesh = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        if mesh and m.geom_group[g] != 2:        # meshes: the visual copy only (no duplicates)
            continue
        if not mesh and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        if mesh:
            mid = int(m.geom_dataid[g])
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            local = _voxel_down(m.mesh_vert[a:a + n].astype(float), spacing)
        else:
            local = _surface_samples(m.geom_size[g].astype(float), spacing)
        world = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        pb = part_body[part]
        R, t = d.xmat[pb].reshape(3, 3), d.xpos[pb]
        pts[part].append((world - t) @ R)
        label = m.body(b).name
        names[part].append(np.full(len(local), label))
    gid, jid = part_body["gripper"], part_body["jaw"]
    Rg, tg = d.xmat[gid].reshape(3, 3), d.xpos[gid]
    T_jaw0 = transform(Rg.T @ d.xmat[jid].reshape(3, 3), Rg.T @ (d.xpos[jid] - tg))
    out = {"T_jaw0": T_jaw0}
    for p in PARTS:
        P = np.vstack(pts[p])
        N = np.concatenate(names[p])
        keep = np.unique(np.floor(P / spacing).astype(np.int64), axis=0, return_index=True)[1]
        keep.sort()
        out[f"pts_{p}"] = P[keep]
        out[f"names_{p}"] = N[keep]
    out.update(_self_table(m, ARM_JOINTS))
    ub = int(m.jnt_bodyid[m.joint(ARM_JOINTS[1]).id])
    up = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != ub or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        world = _voxel_down(m.mesh_vert[a:a + n].astype(float), UPPER_SPACING_M) @ d.geom_xmat[g].reshape(3, 3).T \
            + d.geom_xpos[g]
        up.append((world - d.xpos[ub]) @ d.xmat[ub].reshape(3, 3))
    out["upper_arm"] = np.vstack(up)
    return out


def _self_table(m, arm_joints) -> dict[str, np.ndarray]:
    """Forearm-to-shoulder clearance over (shoulder_lift, elbow_flex)."""
    import mujoco
    d = mujoco.MjData(m)
    sh, fa = m.joint(arm_joints[1]), m.joint(arm_joints[2])
    shoulder_body = int(m.body_parentid[m.jnt_bodyid[sh.id]])
    lower_body = int(m.jnt_bodyid[fa.id])

    def collidable(b):
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
    gs, gl = collidable(shoulder_body), collidable(lower_body)
    lift = np.arange(math.degrees(m.jnt_range[sh.id][0]), math.degrees(m.jnt_range[sh.id][1]) + 1e-9, SELF_STEP_DEG)
    elbow = np.arange(math.degrees(m.jnt_range[fa.id][0]), math.degrees(m.jnt_range[fa.id][1]) + 1e-9, SELF_STEP_DEG)
    grid = np.empty((len(lift), len(elbow)))
    fromto = np.zeros(6)
    for i, a in enumerate(lift):
        for j, b in enumerate(elbow):
            d.qpos[sh.qposadr[0]], d.qpos[fa.qposadr[0]] = math.radians(a), math.radians(b)
            mujoco.mj_kinematics(m, d)
            grid[i, j] = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto) for g1 in gs for g2 in gl)
    return {"self_grid": grid, "self_lift": lift, "self_elbow": elbow}


def main() -> None:
    for fingers in ("stock", "finray"):
        data = extract(fingers)
        np.savez_compressed(_data_path(fingers), **data)
        print(fingers, {k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    main()
