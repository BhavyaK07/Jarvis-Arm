import math
from pathlib import Path

import numpy as np
import pytest

from jarvis_arm.arm import kinematics as K
from jarvis_arm.arm.controller import ArmController
from jarvis_arm.arm.kinematics import ARM_JOINTS, Kinematics, Unreachable, fk, fk_frames, pitch_of
from jarvis_arm.config import load_config
from jarvis_arm.drivers.mocks import MockServoBus


@pytest.fixture
def kin():
    return Kinematics(load_config().joints)


def test_kinematics_has_no_mujoco_dependency():
    assert "mujoco" not in vars(K)          # must run on the Pi without the sim installed


def test_zero_pose_matches_known_geometry():
    p, a = fk([0, 0, 0, 0, 0])
    assert p == pytest.approx([0.391, 0.0, 0.226], abs=1e-3)   # arm stretched forward
    assert a == pytest.approx([1, 0, 0], abs=1e-6)              # fingers point forward


def test_pan_turns_toward_minus_y():
    p, _ = fk([30, 0, 0, 0, 0])
    assert p[1] < 0


# ------------------------------------------------------------ vs MuJoCo
mujoco = None
try:
    import mujoco  # noqa: F811
except ImportError:
    pass
needs_sim = pytest.mark.skipif(
    mujoco is None or not Path(load_config().sim.model_path).exists(),
    reason="MuJoCo / SO-101 model not available")


@needs_sim
def test_fk_matches_mujoco_on_random_poses(kin):
    m = mujoco.MjModel.from_xml_path(load_config().sim.model_path)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    for _ in range(500):
        q = rng.uniform(kin.lo, kin.hi)
        d.qpos[:5] = np.radians(q)
        mujoco.mj_forward(m, d)
        p, a = fk(q)
        assert np.linalg.norm(p - d.site("gripperframe").xpos) < 1e-9
        assert np.linalg.norm(a + d.body("gripper").xmat.reshape(3, 3)[:, 2]) < 1e-9


@needs_sim
def test_camera_fk_matches_sim_camera(kin):
    from jarvis_arm.drivers.sim import SimWorld
    cfg = load_config()
    w = SimWorld(cfg, realtime=False)
    q = cfg.named_poses["scan"]
    for n, deg in zip(ARM_JOINTS, q):
        w.set_joint(n, math.radians(deg))
    mujoco.mj_forward(w.model, w.data)
    assert np.allclose(kin.camera_pose(q), w.camera_pose_cv(), atol=1e-9)


# ------------------------------------------------------------------ IK
@pytest.mark.parametrize("x,y,z,pitch", [
    (0.22, 0.00, 0.05, -90), (0.25, 0.08, 0.03, -90), (0.18, -0.10, 0.08, -90),
    (0.30, 0.00, 0.10, -45), (0.15, 0.05, 0.02, -90), (0.35, 0.00, 0.05, -30),
])
def test_ik_round_trip(kin, x, y, z, pitch):
    sol = kin.ik(x, y, z, pitch)
    assert kin.within_limits(sol.q_deg)
    p, a = fk(sol.q_deg)
    assert np.linalg.norm(p - [x, y, z]) < 1e-3
    assert pitch_of(a) == pytest.approx(pitch, abs=2)


def test_ik_recovers_random_reachable_poses(kin):
    """Pick random joint angles, compute where the tip is, ask IK to get back
    there. (IK may find a different arm shape - only the tip has to match.)"""
    rng = np.random.default_rng(2)
    tried = solved = 0
    while tried < 60:
        q = rng.uniform(kin.lo, kin.hi)
        q[4] = 0
        p, a = fk(q)
        horiz = math.hypot(a[0], a[1])
        radial = math.atan2(p[1], p[0])
        # only poses whose fingers point down/outward in the arm's own plane
        if p[2] < 0.0 or horiz > 0.05 and abs(math.atan2(a[1], a[0]) - radial) > math.radians(3):
            continue
        if p[0] < 0.10 or math.hypot(p[0], p[1]) < 0.12 or a[2] > 0:
            continue                         # in front of the base, fingers not pointing up
        tried += 1
        try:
            sol = kin.ik(*p, pitch_of(a))
        except Unreachable:
            continue
        solved += 1
        assert np.linalg.norm(fk(sol.q_deg)[0] - p) < 1e-3
    assert solved == tried


@pytest.mark.parametrize("target", [(0.60, 0.0, 0.05), (0.0, 0.0, 0.05), (0.20, 0.0, 0.40)])
def test_ik_refuses_unreachable(kin, target):
    with pytest.raises(Unreachable, match="closest attempt"):
        kin.ik(*target, -90)


def test_ik_refuses_roll_outside_limits(kin):
    with pytest.raises(Unreachable, match="roll"):
        kin.ik(0.22, 0, 0.05, -90, roll_deg=170)


def test_ik_steepest_prefers_straight_down(kin):
    _, pitch = kin.ik_steepest(0.20, 0.0, 0.04)
    assert pitch == -90
    _, pitch = kin.ik_steepest(0.20, 0.07, 0.13)          # too high for straight down
    assert -90 < pitch <= -45


def test_ik_prefers_least_motion(kin):
    target = (0.22, 0.03, 0.05, -90)
    near = kin.ik(*target).q_deg
    sol = kin.ik(*target, seed_deg=near)
    assert np.abs(np.array(sol.q_deg) - near).max() < 1.0


# -------------------------------------------------------- controller
@pytest.fixture
def controller():
    cfg = load_config()
    cfg.servo_bus.default_speed_dps = 2000
    c = ArmController(MockServoBus([j.id for j in cfg.joints]), cfg)
    c.start()
    yield c
    c.shutdown()


def test_move_tool_reaches_target(controller):
    r = controller.move_tool(0.22, 0.05, 0.05)
    assert r.ok, r.reason
    p, a = controller.tool_pose()
    assert np.linalg.norm(np.array(p) - [0.22, 0.05, 0.05]) < 0.004    # within servo position tolerance
    assert pitch_of(np.array(a)) < -80


@pytest.mark.parametrize("target,why", [
    ((0.22, 0.0, -0.02), "refused"),        # below the table: safety, before IK
    ((0.60, 0.0, 0.05), "refused"),         # outside workspace radius
    ((0.20, 0.0, 0.37), "unreachable"),     # inside the radius but too high
])
def test_move_tool_refuses(controller, target, why):
    before = controller.joint_positions()
    r = controller.move_tool(*target)
    assert not r.ok and why in r.reason
    assert controller.joint_positions() == pytest.approx(before, abs=0.5)   # didn't move
