import math
import time

import numpy as np
import pytest

from jarvis_arm.arm.kinematics import JointMap
from jarvis_arm.arm.safety import SafetyViolation, check_joint_targets, check_workspace, is_stop_command
from jarvis_arm.drivers.mocks import LinearProjection
from jarvis_arm.drivers.servo_bus import _decode_signed
from jarvis_arm.perception.calibration import Intrinsics, pixel_to_table
from jarvis_arm.world.scene import Scene


@pytest.mark.parametrize("text,expected", [
    ("stop", True), ("STOP!", True), ("please stop now", True), ("halt", True),
    ("stop the arm", True), ("emergency", True),
    ("put the cup down", False), ("unstoppable", False), ("", False), (None, False),
])
def test_stop_detection(text, expected):
    assert is_stop_command(text) is expected


def test_joint_map_roundtrip(cfg):
    jm = JointMap(cfg.joints)
    for deg in (-90.0, -12.3, 0.0, 45.0, 100.0):
        t = jm.deg_to_ticks("elbow_flex", deg)
        assert abs(jm.ticks_to_deg("elbow_flex", t) - deg) < 0.1
    cfg.joints[0].sign = -1
    jm = JointMap(cfg.joints)
    assert jm.deg_to_ticks("shoulder_pan", 90) == 2048 - 1024


def test_joint_limits_refuse_not_clamp(cfg):
    joints = {j.name: j for j in cfg.joints}
    check_joint_targets({"elbow_flex": 10}, joints)
    with pytest.raises(SafetyViolation):
        check_joint_targets({"elbow_flex": 500}, joints)
    with pytest.raises(SafetyViolation):
        check_joint_targets({"elbow_flex": math.nan}, joints)
    with pytest.raises(SafetyViolation):
        check_joint_targets({"nope": 0}, joints)


def test_workspace(cfg):
    check_workspace(0.2, 0.0, 0.05, cfg.workspace)
    with pytest.raises(SafetyViolation):
        check_workspace(0.6, 0.0, 0.05, cfg.workspace)
    with pytest.raises(SafetyViolation):
        check_workspace(0.2, 0.0, -0.01, cfg.workspace)


def test_sign_magnitude_decode():
    assert _decode_signed(0x0064, 10) == 100
    assert _decode_signed(0x0464, 10) == -100


def test_pixel_to_table_straight_down():
    intr = Intrinsics(fx=1000, fy=1000, cx=640, cy=360)
    # Camera 0.3 m above (0.2, 0) looking straight down: cam +z -> base -z,
    # cam +x -> base -y, cam +y -> base -x.
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    T[:3, 3] = [0.2, 0.0, 0.3]
    assert pixel_to_table(640, 360, intr, T) == pytest.approx((0.2, 0.0))
    x, y = pixel_to_table(740, 360, intr, T)   # 100 px right -> 3 cm robot-right
    assert (x, y) == pytest.approx((0.2, -0.03))
    T_up = T.copy()
    T_up[:3, :3] = np.diag([1, 1, 1])          # looking up: ray never hits table
    assert pixel_to_table(640, 360, intr, T_up) is None


def test_linear_projection_roundtrip():
    p = LinearProjection()
    assert p.to_table(*p.to_pixel(0.25, -0.1)) == pytest.approx((0.25, -0.1))


def test_scene_merges_and_tracks():
    s = Scene()
    a = s.observe("red cup", 0.2, 0.0, 0.9)
    b = s.observe("red cup", 0.21, 0.01, 0.8)
    c = s.observe("red cup", 0.3, 0.1, 0.8)
    assert a.id == b.id != c.id
    s.mark_unseen_missing({a.id})
    assert s.get(c.id).status == "missing"


def test_controller_moves_and_halts(controller):
    r = controller.move_to_named("scan")
    assert r.ok, r.reason
    pos = controller.joint_positions()
    assert pos["elbow_flex"] == pytest.approx(controller.cfg.named_poses["scan"][2], abs=2)
    assert not controller.move_joints({"elbow_flex": 999}).ok   # refused
    controller.halt("test")
    r = controller.move_to_named("home")
    assert not r.ok and "halted" in r.reason
    controller.resume()
    assert controller.move_to_named("home").ok
    assert controller.is_alive()


def test_halt_mid_move_holds_position(cfg, controller):
    cfg.servo_bus.default_speed_dps = 20
    controller.move_joints({"shoulder_pan": 90}, wait=False)
    time.sleep(0.3)
    controller.halt("test")
    time.sleep(0.2)
    p1 = controller.joint_positions()["shoulder_pan"]
    time.sleep(0.3)
    p2 = controller.joint_positions()["shoulder_pan"]
    assert 0 < p1 < 30 and abs(p2 - p1) < 0.5


def test_overload_triggers_halt(controller, bus, cfg):
    bus.load_override[cfg.joints[1].id] = 95.0
    time.sleep(0.3)
    assert not controller.halted                      # a brief spike is tolerated
    time.sleep(cfg.servo_bus.overload_hold_s + 0.5)
    assert controller.halted and "overload" in controller.halt_reason


def test_one_hot_reading_does_not_halt_but_sustained_heat_does(controller, bus, cfg):
    # Real arm 2026-12-17: one corrupted reply read 75 C on a 31 C servo and halted the test.
    sid = cfg.joints[0].id
    bus.temp_override[sid] = 75.0
    time.sleep(0.15)
    bus.temp_override.pop(sid)
    time.sleep(cfg.servo_bus.overtemp_hold_s + 0.3)
    assert not controller.halted
    bus.temp_override[sid] = 75.0
    time.sleep(cfg.servo_bus.overtemp_hold_s + 0.5)
    assert controller.halted and "overtemp" in controller.halt_reason


class _FakeSdk:
    """Feetech SDK stand-in: replies to the 8-byte telemetry read from a script."""
    COMM_SUCCESS = 0

    def __init__(self, replies):
        self.replies = list(replies)

    def readTxRx(self, port, i, addr, n):
        return self.replies.pop(0), 0, 0


def test_bus_filters_temperature_spikes_but_follows_real_heat():
    from jarvis_arm.drivers.servo_bus import TEMP_CONFIRM_READS, FeetechServoBus

    def reply(temp, volts=122):
        return [0, 8, 0, 0, 0, 0, volts, temp]

    bus = FeetechServoBus("/dev/null")
    # The real arm's sequence (servo 4, 2026-12-17), then slow real heating, then a sustained jump.
    temps = [32, 44, 105, 105, 32, 33, 35, 38, 41] + [70] * TEMP_CONFIRM_READS
    bus._scs = bus._pkt = _FakeSdk([reply(t) for t in temps])
    seen = [bus.read_telemetry([1])[1].temp_c for _ in temps]
    assert seen[:5] == [32, 32, 32, 32, 32]                  # spikes ignored, no error
    assert seen[5:9] == [33, 35, 38, 41]                     # gradual heating passes through
    assert seen[-1] == 70 and seen[-2] == 41                 # a level that holds is believed
    assert bus.temp_glitches[1] >= 3

    bus._pkt.replies = [reply(31, volts=3), reply(31, volts=3)]
    with pytest.raises(Exception, match="implausible"):      # impossible voltage twice: a bus error
        bus.read_telemetry([1])


def test_scene_merges_renamed_object_but_not_neighbours():
    s = Scene()
    a = s.observe("red block", 0.20, 0.00, 1.0)        # scan's name
    b = s.observe("red circle", 0.205, 0.005, 1.0)     # find's name, same spot
    assert a.id == b.id and a.aliases == ["red circle"]
    bowl = s.observe("blue bowl", 0.25, -0.10, 1.0)
    cup = s.observe("red cup", 0.25, -0.10, 1.0)        # cup placed in the bowl
    assert cup.id != bowl.id


def test_torque_on_does_not_jump_to_a_stale_goal(cfg):
    # A real STS3215 keeps its last goal while torque is off (e.g. after joint_calib,
    # where the arm is moved by hand). Enabling torque must not drive back to it.
    from jarvis_arm.arm.controller import ArmController
    from jarvis_arm.drivers.mocks import MockServoBus
    bus = MockServoBus([j.id for j in cfg.joints])
    bus.sync_write_goals({j.id: 1000 for j in cfg.joints}, speed=0)   # old goal, torque off
    c = ArmController(bus, cfg)
    c.start()
    try:
        time.sleep(0.1)
        assert all(p == 2048 for p in bus.read_positions([j.id for j in cfg.joints]).values())
    finally:
        c.shutdown()
