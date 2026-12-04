"""The planner's model of the gripper and fingers (arm/gripper_model.py) and the
side grasp built on it (skills/side_grasp.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis_arm.arm.gripper_model import GripperModel, Obstacle, clearance, joint_path
from jarvis_arm.arm.kinematics import ARM_JOINTS, Kinematics
from jarvis_arm.config import load_config
from jarvis_arm.skills import side_grasp
from jarvis_arm.world.scene import Scene, SceneObject

mujoco = pytest.importorskip("mujoco")


@pytest.mark.parametrize("fingers", ["stock", "finray"])
def test_stored_points_match_the_sim_model(fingers):
    """The .npz files are generated from the sim; regenerate them
    (python -m jarvis_arm.arm.gripper_model) whenever the sim geometry changes."""
    from jarvis_arm.arm.gripper_model import PARTS, extract
    stored, fresh = GripperModel.load(fingers), extract(fingers)
    np.testing.assert_allclose(stored.T_jaw0, fresh["T_jaw0"], atol=1e-6)
    for p in PARTS:
        np.testing.assert_allclose(stored.points[p], fresh[f"pts_{p}"], atol=1e-6)


@pytest.mark.parametrize("fingers", ["stock", "finray"])
def test_model_follows_the_sim_at_any_pose_and_opening(fingers):
    """Every finger box in the sim has model points right around it, wherever the
    arm is and however wide the jaw is open."""
    from jarvis_arm.drivers.sim import build_model
    cfg = load_config()
    cfg.gripper.fingers = fingers
    m = build_model(cfg)
    d = mujoco.MjData(m)
    gm = GripperModel.load(fingers)
    rng = np.random.default_rng(1)
    for _ in range(4):
        q, jaw = list(rng.uniform(-60, 60, 5)), float(rng.uniform(-10, 100))
        for n, v in zip(ARM_JOINTS, q):
            d.qpos[m.joint(n).qposadr[0]] = math.radians(v)
        d.qpos[m.joint("gripper").qposadr[0]] = math.radians(jaw)
        mujoco.mj_forward(m, d)
        pts, names = gm.world_points(q, jaw)
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or not (body.startswith("fin_") or "pad" in m.geom(g).name):
                continue
            near = np.linalg.norm(pts - d.geom_xpos[g], axis=1).min()
            assert near <= m.geom_size[g].max() + 0.004, (body, near)


def test_moving_fin_reach_matches_the_old_hand_measurement():
    """At the 70 deg pre-grasp the Fin-Ray moving fin tip is ~98 mm out and 66 mm
    down (FingerGeom.moving_sweep, measured by hand on 2026-11-29)."""
    gm = GripperModel.load("finray")
    T = gm.jaw_pose(70)
    P = gm.points["jaw"] @ T[:3, :3].T + T[:3, 3]
    assert P[:, 0].max() == pytest.approx(0.098, abs=0.003)
    assert P[:, 2].min() == pytest.approx(-0.066, abs=0.003)


def test_clearance_to_table_and_cylinders():
    P = np.array([[0.20, 0.0, 0.05], [0.25, 0.0, 0.02]])
    names = np.array(["a", "b"])
    c = clearance(P, names, [], table_z=0.0)
    assert c.dist_m == pytest.approx(0.02) and c.part == "b" and c.what == "table"
    can = Obstacle(0.25, 0.05, 0.02, 0.09, "can")
    c = clearance(P, names, [can], table_z=None)
    assert c.dist_m == pytest.approx(0.03) and c.what == "can"          # beside it
    over = Obstacle(0.20, 0.0, 0.02, 0.03, "low")
    assert clearance(P, names, [over], None).dist_m == pytest.approx(0.02)   # above its top


def test_joint_path_moves_every_joint_at_the_same_speed():
    """The controller drives all joints at one deg/s, so a joint with a short move
    finishes early: the path bends (not a straight line in joint space)."""
    path = joint_path([0, 0, 0, 0, 0], [30, 6, 0, 0, 0], step_deg=3)
    assert path[0].tolist() == [0, 0, 0, 0, 0] and path[-1].tolist() == [30, 6, 0, 0, 0]
    assert path[2][1] == 6 and path[2][0] == 6          # the short joint is done after 6 deg


def _ctx(fingers):
    cfg = load_config()
    cfg.gripper.fingers = fingers
    return SimpleNamespace(cfg=cfg, controller=SimpleNamespace(kin=Kinematics(cfg.joints, fingers)), scene=Scene())


@pytest.mark.parametrize("fingers", ["stock", "finray"])
def test_side_grasp_plan_for_a_can_keeps_every_part_clear(fingers):
    ctx = _ctx(fingers)
    x, y, top, w = 0.24, 0.0, 0.09, 0.041
    can = SceneObject("o1", "purple can", x, y, 1.0)
    q_now = list(ctx.controller.kin.ik_steepest(x, y, top + 0.04, 0.0, tool="grasp")[0].q_deg)
    p, why = side_grasp.plan(ctx, can, x, y, top, w, q_now)
    assert p is not None, why
    gm = GripperModel.load(fingers)
    R = None
    from jarvis_arm.arm.kinematics import fk_frames
    R = fk_frames(p.going_in[-1])["wrist_roll"][:3, :3]
    assert abs(R[2, 0]) < 0.2                                  # jaw closes horizontally across the can
    assert R[2, 1] > -0.2                                      # camera not underneath
    # nothing but the can between the fingers touches anything on the way in
    target = Obstacle(x, y, w / 2, top, "can")
    for q in [p.q_pre, *p.going_in]:
        pts, names = gm.world_points(q, p.fit.opening)
        assert clearance(pts, names, [target], 0.0).dist_m > 0.001


def test_side_grasp_refuses_when_a_neighbour_is_in_the_way():
    ctx = _ctx("finray")
    x, y, top, w = 0.24, 0.0, 0.09, 0.041
    can = ctx.scene.observe("purple can", x, y, 1.0, width=w)
    q_now = list(ctx.controller.kin.ik_steepest(x, y, top + 0.04, 0.0, tool="grasp")[0].q_deg)
    assert side_grasp.plan(ctx, can, x, y, top, w, q_now)[0] is not None
    ctx.scene.observe("red cup", 0.15, 0.0, 1.0, width=0.05)    # between the base and the can
    p, why = side_grasp.plan(ctx, can, x, y, top, w, q_now)
    assert p is None and "red cup" in why


def test_only_tall_cylinder_like_things_get_a_side_grasp():
    assert side_grasp.looks_cylindrical("purple can", 0.09, 0.04)
    assert side_grasp.looks_cylindrical("red cup", 0.08, 0.05)
    assert not side_grasp.looks_cylindrical("red cup", 0.03, 0.05)          # too short to need it
    assert not side_grasp.looks_cylindrical("green block", 0.09, 0.03)


def test_forearm_shoulder_self_collision_table():
    """With the shoulder low and the elbow folded past ~88 deg the forearm hits the
    shoulder bracket; the elbow overloaded there in sim (2026-12-03)."""
    gm = GripperModel.load("finray")
    assert gm.self_clearance([4, -55, 91, 4, -90]) < 0          # the pose that overloaded
    assert gm.self_clearance([0, -80, 10, -15, 0]) > 0.02       # home
    assert gm.self_clearance([0, 0, 0, 0, 0]) > 0.02


def test_held_object_is_checked_with_the_gripper():
    gm = GripperModel.load("finray")
    up = np.array([0.0, 0.64, 0.77]) / np.linalg.norm([0.0, 0.64, 0.77])
    loaded = side_grasp.with_held(gm, [0.016, 0, -0.084], up, 0.04, 0.05, 0.02)
    extra = len(loaded.points["gripper"]) - len(gm.points["gripper"])
    assert extra > 100
    held = loaded.points["gripper"][-extra:]
    # every held point lies on the cylinder's surface (or caps) around its axis
    rel = held - np.array([0.016, 0, -0.084])
    t = rel @ up
    radial = np.linalg.norm(rel - np.outer(t, up), axis=1)
    assert t.min() == pytest.approx(-0.04, abs=1e-6) and t.max() == pytest.approx(0.05, abs=0.006)
    assert radial.max() == pytest.approx(0.02, abs=1e-6)


@pytest.mark.parametrize("fingers", ["stock", "finray"])
def test_camera_mount_vs_upper_arm_is_a_self_collision(fingers):
    """Elbow ~50 deg, wrist flexed ~84 deg, roll 90: the camera mount presses on the
    upper arm (stock trials 4/9/10 overloaded there, sim 2026-12-03). Same pose at
    roll 0, or with the wrist less flexed, is clear."""
    gm = GripperModel.load(fingers)
    assert gm.self_clearance([21, -43, 50, 84, 90]) < 0
    assert gm.self_clearance([21, -43, 50, 84, 0]) > 0.01
    assert gm.self_clearance([21, -43, 50, 60, 90]) > 0.003
