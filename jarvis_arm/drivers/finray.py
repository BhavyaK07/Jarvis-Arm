"""Fin-Ray fingers for the MuJoCo sim (XLeRobot SO-101 soft fin, TPU 95A).

A Fin-Ray finger is a triangle: a flexible CONTACT flank (faces the object), a
flexible BACK flank, joined at the tip, with thin ribs across. Push the middle
of the contact flank and the ribs drag the tip TOWARD the object, so the finger
wraps around it instead of bending away like a plain cantilever. That wrap is
why it holds things a rigid fingertip lets slip.

Sim model (a planar linkage, so the wrap comes out of the geometry, not a fudge):
    - each flank is a chain of N stiff boxes joined by spring hinges (the TPU's
      bending stiffness),
    - the two flank tips are pinned together (equality "connect"),
    - each rib is a fixed-length tendon between matching flank joints.
Only the contact flank collides.

Geometry measured 2026-11-29 from XLeRobot `hardware/SO101_soft_fin.stl` (Apache-2.0),
registered onto the stock SO-101 jaw meshes by ICP (cad/ notes in HANDOFF):
fin 67 mm long, 24 mm deep at the root, ~24 -> 12 mm wide; the fixed fin's
contact face sits at x = -14.2 mm (stock finger -10.5), the moving one at
x_jaw = -10.1 mm (stock -8.3). Stiffness is an ESTIMATE (TPU 95A, E ~ 40 MPa)
tuned so a 2 N push mid-face dents it a few mm; re-measure on the printed fin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover - sim extra not installed
    mujoco = None


@dataclass(frozen=True)
class FinRayGeom:
    length: float = 0.067       # root -> tip along the contact face
    depth: float = 0.024        # contact face -> back flank at the root
    wall: float = 0.0025        # flank thickness
    width_root: float = 0.024
    width_tip: float = 0.012
    segments: int = 4
    ribs: bool = True
    stiffness: float = 0.06     # N*m/rad per hinge (EI/l for a 2.5 mm TPU wall, ~18 mm wide)
    root_stiffness: float = 5.0 # the flanks are clamped into the root block: much stiffer there
    damping: float = 0.002
    armature: float = 2e-5      # keeps the light segments numerically stable at 2 ms steps
    seg_mass: float = 0.0015
    friction: tuple[float, float, float] = (1.5, 0.02, 0.002)   # TPU on most things: grippy


@dataclass(frozen=True)
class Mount:
    """Where a fin's root sits in its jaw body: `origin` is the root end of the
    contact face; `length_dir` points along the finger, `normal` toward the object."""
    body: str
    origin: tuple[float, float, float]
    length_dir: tuple[float, float, float]
    normal: tuple[float, float, float]


FIXED_MOUNT = Mount("gripper", (-0.0142, 0.0008, -0.0401), (0.09, 0.0, -1.0), (1.0, 0.0, 0.09))
MOVING_MOUNT = Mount("moving_jaw_so101_v1", (-0.0101, -0.0195, 0.0179), (-0.05, -1.0, 0.0), (-1.0, 0.05, 0.0))
GEOM = FinRayGeom()


def _frame(m: Mount) -> np.ndarray:
    u = np.asarray(m.length_dir, float)
    u /= np.linalg.norm(u)
    n = np.asarray(m.normal, float)
    n -= u * (n @ u)
    n /= np.linalg.norm(n)
    return np.column_stack([u, n, np.cross(u, n)])     # local x = along, y = toward object, z = width


def _quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return list(q)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def add_finray(spec: "mujoco.MjSpec", name: str, mount: Mount, g: FinRayGeom = GEOM) -> None:
    """Build one fin under `mount.body`. Bodies: {name}_c0..c{N-1} (contact flank),
    {name}_b0.. (back flank); geoms {name}_c*_geom are the contact surfaces."""
    parent = spec.body(mount.body)
    root = parent.add_body(name=f"{name}_root", pos=list(mount.origin), quat=_quat(_frame(mount)))
    N, L, D = g.segments, g.length, g.depth
    seg = L / N

    def width(t: float) -> float:
        return g.width_root + (g.width_tip - g.width_root) * t

    def chain(prefix: str, points: np.ndarray, contact: bool):
        """Bodies hinged at each point, each a box reaching to the next point.
        Returns the bodies and their local-frame lengths."""
        bodies, cur, prev_angle = [], root, 0.0
        for i in range(N):
            p0, p1 = points[i], points[i + 1]
            d = p1 - p0
            ang = float(np.arctan2(d[1], d[0]))
            ln = float(np.hypot(d[0], d[1]))
            pos = p0 if i == 0 else np.array([bodies[-1][1], 0.0])
            rel = ang - prev_angle
            b = cur.add_body(name=f"{name}_{prefix}{i}", pos=[pos[0], pos[1], 0.0],
                             quat=_quat(_rot_z(rel)))
            b.add_joint(name=f"{name}_{prefix}{i}_j", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                        stiffness=g.root_stiffness if i == 0 else g.stiffness,
                        damping=g.damping, armature=g.armature, frictionloss=0.0)   # the model default is 0.1
            t_mid = (i + 0.5) / N
            # the wall lies BEHIND the contact surface (local -y), so the surface is at y = 0
            gy = -g.wall / 2 if contact else 0.0
            kw = dict(name=f"{name}_{prefix}{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[ln / 2, g.wall / 2, width(t_mid) / 2], pos=[ln / 2, gy, 0],
                      mass=g.seg_mass, group=3, rgba=[0.15, 0.15, 0.17, 1] if contact else [0.3, 0.3, 0.33, 1])
            if contact:
                kw.update(friction=list(g.friction), condim=4, solref=[0.004, 1])
            else:
                kw.update(contype=0, conaffinity=0)
            b.add_geom(**kw)
            b.add_site(name=f"{name}_{prefix}{i}_s", pos=[0, 0, 0])
            if i == N - 1:
                b.add_site(name=f"{name}_{prefix}tip_s", pos=[ln, 0, 0])
            bodies.append((b, ln))
            cur, prev_angle = b, ang
        return bodies

    ts = np.linspace(0, 1, N + 1)
    contact_pts = np.column_stack([ts * L, np.zeros(N + 1)])
    back_pts = np.column_stack([ts * L, -D * (1 - ts)])
    chain("c", contact_pts, True)
    chain("b", back_pts, False)

    # tips pinned together; ribs keep the flank joints at their rest distance
    spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE,
                      name1=f"{name}_ctip_s", name2=f"{name}_btip_s", solref=[0.004, 1])
    for i in range(1, N if g.ribs else 1):
        t = spec.add_tendon(name=f"{name}_rib{i}")
        t.wrap_site(f"{name}_c{i}_s")
        t.wrap_site(f"{name}_b{i}_s")
        spec.add_equality(type=mujoco.mjtEq.mjEQ_TENDON, name1=f"{name}_rib{i}", solref=[0.004, 1])
