"""tools/wave against the mock servo bus."""
import jarvis_arm.tools.wave as wv


def fast(monkeypatch):
    monkeypatch.setattr(wv, "TRAVEL_DPS", 2000.0)
    monkeypatch.setattr(wv, "WAVE_DPS", 2000.0)


def test_wave_ends_at_home_and_never_touches_wrist_roll(cfg, controller, monkeypatch):
    fast(monkeypatch)
    roll = controller.joint_positions()["wrist_roll"]
    sent = []
    real = controller.move_joints
    monkeypatch.setattr(controller, "move_joints", lambda t, **k: (sent.append(dict(t)), real(t, **k))[1])
    held = []
    res = wv.wave(controller, cfg, waves=2, hold=lambda: held.append(controller.joint_positions()["wrist_flex"]))
    assert res.ok, res.reason
    assert held and abs(held[0] - wv.WRIST_BACK) < 2.5           # paused once, at the end of a swing
    assert sent and not any("wrist_roll" in t for t in sent)     # the wrist never turns
    assert abs(controller.joint_positions()["wrist_roll"] - roll) < 0.5
    q = controller.joint_positions()
    home = dict(zip([j.name for j in cfg.arm_joints], cfg.named_poses["home"]))
    home.pop("wrist_roll")
    assert all(abs(q[n] - v) < 2.5 for n, v in home.items())


def test_wave_refuses_when_a_joint_reads_outside_its_range(cfg, controller, monkeypatch):
    fast(monkeypatch)
    pos = controller.joint_positions()
    monkeypatch.setattr(controller, "joint_positions", lambda: {**pos, "wrist_roll": 175.0})
    res = wv.wave(controller, cfg)
    assert not res.ok and "wrist_roll" in res.reason


def test_shoulder_resting_on_its_stop_past_the_soft_limit_is_allowed(cfg, controller, monkeypatch):
    fast(monkeypatch)
    pos = controller.joint_positions()
    monkeypatch.setattr(controller, "joint_positions", lambda: {**pos, "shoulder_lift": -109.8})
    assert wv.out_of_range(controller, cfg) == []                 # real arm at rest, 2026-12-20
    monkeypatch.setattr(controller, "joint_positions", lambda: {**pos, "shoulder_lift": -130.0})
    assert "shoulder_lift" in wv.out_of_range(controller, cfg)[0]
