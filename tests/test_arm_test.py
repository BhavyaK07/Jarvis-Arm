"""tools/arm_test against the mock servo bus, with a scripted person answering."""
import jarvis_arm.tools.arm_test as at
from jarvis_arm.tools.arm_test import ArmTest, describe_motion


def fast(monkeypatch):
    for k in ("NUDGE_DPS", "POSE_DPS", "PUSH_DPS"):
        monkeypatch.setattr(at, k, 2000.0)


def answers(*replies, default=""):
    it = iter(replies)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return next(it, default)
    return ask, asked


def test_describe_motion():
    assert describe_motion([0, 0, 0], [0.05, -0.02, 0.0]) == "forward 5 cm, right 2 cm"
    assert describe_motion([0, 0, 0], [0.0, 0.0, -0.001]) == "barely (under 1 cm)"


def test_all_stages_pass_on_a_healthy_arm(cfg, controller, monkeypatch):
    fast(monkeypatch)
    ask, asked = answers(default="")          # Enter / yes to everything, skip the ruler
    out = []
    t = ArmTest(controller, cfg, ask=ask, out=out.append)
    assert t.run(("bus", "joints", "gripper", "poses")), out
    assert any("tip should move" in p for p in asked)
    q = controller.joint_positions()
    assert all(abs(q[n] - v) < 2.5 for n, v in zip(at.ARM_JOINTS, cfg.named_poses["home"]))


def test_wrong_way_stops_and_names_the_joint(cfg, controller, monkeypatch):
    fast(monkeypatch)
    start = controller.joint_positions()["shoulder_pan"]
    ask, _ = answers("", "n")                 # move pan, "did it move that way?" -> no
    out = []
    assert not ArmTest(controller, cfg, ask=ask, out=out.append).run(("joints",))
    text = "\n".join(out)
    assert "shoulder_pan moved the wrong way" in text and "joint_calib" in text
    assert abs(controller.joint_positions()["shoulder_pan"] - start) < 2.5   # put back


def test_low_voltage_stops_before_moving(cfg, controller, bus, monkeypatch):
    fast(monkeypatch)
    import time
    from jarvis_arm.drivers.servo_bus import ServoTelemetry
    real = bus.read_telemetry
    bus.read_telemetry = lambda ids: {i: ServoTelemetry(t.position, t.load_pct, 6.8, t.temp_c)
                                      for i, t in real(ids).items()}
    time.sleep(0.3)
    out = []
    ask, asked = answers()
    assert not ArmTest(controller, cfg, ask=ask, out=out.append).run(("bus", "joints"))
    assert "12 V supply" in "\n".join(out) and not asked


def test_tip_height_mismatch_warns(cfg, controller, monkeypatch):
    fast(monkeypatch)
    ask, _ = answers("", "", "3")             # home, scan, then "the tip is 3 cm up"
    out = []
    assert not ArmTest(controller, cfg, ask=ask, out=out.append).run(("poses",))
    assert "tip height off" in "\n".join(out)


def test_push_without_contact_warns(cfg, controller, monkeypatch):
    fast(monkeypatch)
    ask, _ = answers("y", "", "")             # yes test it, start, move back
    out = []
    assert not ArmTest(controller, cfg, ask=ask, out=out.append).run(("push",))
    assert "went all the way" in "\n".join(out)
