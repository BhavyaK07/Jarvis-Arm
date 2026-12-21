"""Joint calibration against a fake bus: a scripted 'hand' poses the arm the way
each prompt asks, with servo horns mounted in arbitrary (but known) ways. The
calibration must recover how each servo maps to the sim's joint angles."""
import pytest

from jarvis_arm.arm.kinematics import JointMap
from jarvis_arm.config import load_config
from jarvis_arm.drivers.servo_bus import ServoTelemetry
from jarvis_arm.tools import joint_calib as jc

DPT = jc.DEG_PER_TICK


class FakeBus:
    def __init__(self, ids, volts=12.1):
        self.ticks = {i: 2048 for i in ids}
        self.volts, self.torque, self.alive = volts, {}, set(ids)

    def ping(self, i):
        return i in self.alive

    def set_torque(self, ids, enable):
        self.torque.update({i: enable for i in ids})

    def read_positions(self, ids):
        return {i: self.ticks[i] for i in ids}

    def read_telemetry(self, ids):
        return {i: ServoTelemetry(self.ticks[i], 0.0, self.volts, 25.0) for i in ids}


class Arm:
    """How each real servo is mounted: tick = (zero_tick + sign * deg / DPT) mod 4096,
    and how far its printed parts let it travel (sim degrees)."""
    def __init__(self, cfg, mount):
        self.cfg, self.mount = cfg, mount           # name -> (tick at sim angle 0, sign, (lo, hi))
        self.ids = {j.name: j.id for j in cfg.joints}
        self.bus = FakeBus(list(self.ids.values()))
        self.pose = {j.name: (j.min_deg if j.name == "gripper" else 0.0) for j in cfg.joints}
        self.rest = dict(self.pose)                  # the zero-picture pose
        self.apply()

    def apply(self):
        for n, deg in self.pose.items():
            z, s, _ = self.mount[n]
            self.bus.ticks[self.ids[n]] = round(z + s * deg / DPT) % 4096

    def hand(self, prompt, poll):
        """What a careful user does for each prompt."""
        name = next((n for n in self.ids if prompt.startswith(f"[{n}]")), None)
        if name is None:                                 # zero pose: already there
            poll()
            return
        lo, hi = self.mount[name][2]
        start = self.pose[name]
        if "way the picture shows" in prompt:            # turn it the sim's + way
            for k in range(1, 40):
                self.pose[name] = start + k
                self.apply()
                if poll():
                    break
            return
        for target in (lo, hi, self.rest[name]):         # sweep both end stops, then back, smoothly
            while self.pose[name] != target:
                step = max(-5.0, min(5.0, target - self.pose[name]))
                self.pose[name] += step
                self.apply()
                poll()


MOUNT = {
    "shoulder_pan": (2600, -1, (-112.0, 112.0)),   # horn on backwards
    "shoulder_lift": (2048, 1, (-104.0, 101.0)),
    "elbow_flex": (1500, 1, (-99.0, 97.0)),
    "wrist_flex": (2100, -1, (-98.0, 98.0)),
    "wrist_roll": (2048, 1, (-160.0, 165.0)),
    "gripper": (900, 1, (-10.0, 101.0)),           # tick 900 = sim angle 0; closed = -10
}


@pytest.fixture
def cfg():
    return load_config()


def calibrate(cfg, mount):
    arm = Arm(cfg, mount)
    cal = jc.Calibrator(arm.bus, cfg, arm.hand, say=lambda t: None, poll_s=0)
    return arm, cal, cal.run()


def test_recovers_offsets_signs_and_limits(cfg):
    arm, cal, res = calibrate(cfg, MOUNT)
    assert [r.name for r in res] == [j.name for j in cfg.joints]
    assert not any(arm.bus.torque.values())                      # limp the whole time
    for r in res:
        z, s, (lo, hi) = MOUNT[r.name]
        assert r.sign == s, r.name
        assert abs(r.offset_ticks - z) <= 1, (r.name, r.offset_ticks, z)
        sim = next(j for j in cfg.joints if j.name == r.name)
        mlo, mhi = cal.limits(r)
        assert mlo == pytest.approx(max(lo + jc.LIMIT_MARGIN_DEG, sim.min_deg), abs=0.2)
        assert mhi == pytest.approx(min(hi - jc.LIMIT_MARGIN_DEG, sim.max_deg), abs=0.2)
        assert not r.notes, (r.name, r.notes)


def test_calibrated_jointmap_reads_sim_angles(cfg, tmp_path):
    arm, cal, res = calibrate(cfg, MOUNT)
    path = jc.save(res, cal, tmp_path / "joints.yaml", port="/dev/fake")
    real = load_config()
    assert jc.apply_calibration(real, path)
    jm = JointMap(real.joints)
    arm.pose.update(shoulder_pan=40.0, wrist_flex=-25.0, gripper=30.0)
    arm.apply()
    pos = arm.bus.read_positions(jm.ids)
    for name, want in (("shoulder_pan", 40.0), ("wrist_flex", -25.0), ("gripper", 30.0), ("elbow_flex", 0.0)):
        assert jm.ticks_to_deg(name, pos[jm.by_name[name].id]) == pytest.approx(want, abs=0.2)
        assert jm.deg_to_ticks(name, want) == pytest.approx(pos[jm.by_name[name].id], abs=1)


def test_flags_a_travel_across_the_wrap_point(cfg):
    mount = dict(MOUNT, elbow_flex=(400, 1, (-99.0, 97.0)))     # 99 deg below tick 400 crosses 0
    _, _, res = calibrate(cfg, mount)
    elbow = next(r for r in res if r.name == "elbow_flex")
    assert elbow.sign == 1 and abs(elbow.offset_ticks - 400) <= 1  # still measured right...
    assert any("wrap point" in n for n in elbow.notes)            # ...but the user is told to refit the horn


def test_flags_an_off_centre_zero_pose(cfg):
    _, cal, _ = calibrate(cfg, MOUNT)
    r = jc.JointResult("shoulder_lift", 2048, lo_ticks=round(-60 / DPT), hi_ticks=round(140 / DPT))
    cal.review(r)
    assert any("zero pose was probably off" in n for n in r.notes)


def test_refuses_with_a_missing_servo_or_bad_supply(cfg):
    arm = Arm(cfg, MOUNT)
    said = []
    arm.bus.alive.discard(3)
    assert not jc.Calibrator(arm.bus, cfg, arm.hand, say=said.append).check_bus()
    assert "elbow_flex (id 3)" in said[-1]
    arm = Arm(cfg, MOUNT)
    arm.bus.volts = 5.0                                          # USB only, no 12 V
    assert not jc.Calibrator(arm.bus, cfg, arm.hand, say=said.append).check_bus()
    assert "voltage" in said[-1]


def test_apply_without_a_file_or_with_a_missing_joint(cfg, tmp_path):
    assert not jc.apply_calibration(cfg, tmp_path / "none.yaml")
    bad = tmp_path / "joints.yaml"
    bad.write_text("joints:\n  shoulder_pan: {offset_ticks: 2000, sign: 1, min_deg: -100, max_deg: 100}\n")
    with pytest.raises(ValueError, match="shoulder_lift"):
        jc.apply_calibration(cfg, bad)


# ---------------------------------------------------------------- --fix-wrap
class OffsetBus:
    """Servos with a homing-offset register: reading = actual - offset (mod one turn).
    sign=-1 plays a servo that adds it instead."""

    def __init__(self, actual, sign=1):
        self.actual, self.sign = dict(actual), sign
        self.ofs = {i: 0 for i in actual}
        self.torque = {i: True for i in actual}

    def set_torque(self, ids, enable):
        for i in ids:
            self.torque[i] = enable

    def read_homing_offset(self, i):
        return self.ofs[i]

    def write_homing_offset(self, i, v):
        assert -2047 <= v <= 2047 and not self.torque[i]
        self.ofs[i] = v

    def read_positions(self, ids):
        return {i: (self.actual[i] - self.sign * self.ofs[i]) % 4096 for i in ids}


USER_CAL = """# Written by jarvis_arm.tools.joint_calib.
calibrated: '2026-12-12'
joints:
  shoulder_pan: {offset_ticks: 555, sign: -1, min_deg: -110.0, max_deg: 108.1, notes: ["its travel crosses the servo's 4095->0 wrap point (ticks -709..1911)"]}
  shoulder_lift: {offset_ticks: 239, sign: 1, min_deg: -98.5, max_deg: 100.0}
  elbow_flex: {offset_ticks: 343, sign: -1, min_deg: -87.3, max_deg: 96.0}
  wrist_flex: {offset_ticks: 3483, sign: 1, min_deg: -95.0, max_deg: 95.0}
  wrist_roll: {offset_ticks: 2582, sign: -1, min_deg: -157.0, max_deg: 162.0}
  gripper: {offset_ticks: 3117, sign: 1, min_deg: -7.4, max_deg: 100.0}
"""


@pytest.mark.parametrize("servo_sign", [1, -1])
def test_fix_wrap_recentres_and_keeps_the_angles(cfg, tmp_path, servo_sign):
    # The user's real calibration (2026-12-12): every joint crossed the wrap point.
    path = tmp_path / "joints.yaml"
    path.write_text(USER_CAL)
    with pytest.raises(jc.CalibrationError, match="--fix-wrap"):
        jc.apply_calibration(load_config(), path)

    old = load_config()
    raw = jc.yaml.safe_load(USER_CAL)["joints"]
    old.joints = [j.model_copy(update={k: raw[j.name][k] for k in ("offset_ticks", "sign", "min_deg", "max_deg")})
                  for j in old.joints]
    pose = {"shoulder_pan": 100.0, "shoulder_lift": -90.0, "elbow_flex": 90.0, "wrist_flex": 0.0,
            "wrist_roll": 160.0, "gripper": 0.0}              # near the ends: across the wrap for most
    bus = OffsetBus({j.id: round(j.offset_ticks + j.sign * pose[j.name] / jc.DEG_PER_TICK) % 4096
                     for j in old.joints}, servo_sign)
    out = []
    assert jc.fix_wrap(bus, cfg, path, say=out.append), out

    new = load_config()
    assert jc.apply_calibration(new, path)                       # no longer refused
    jm = JointMap(new.joints)
    read = bus.read_positions([j.id for j in new.joints])
    for j in new.joints:
        assert abs(jm.ticks_to_deg(j.name, read[j.id]) - pose[j.name]) < 0.2, j.name
        assert not jc.crosses_wrap(j.offset_ticks, j.sign, j.min_deg, j.max_deg)
    text = path.read_text()
    assert text.startswith("# Written by") and "wrap point" not in text and "homing offset written" in text


def test_fix_wrap_restores_the_offset_if_the_reading_is_wrong(cfg, tmp_path):
    path = tmp_path / "joints.yaml"
    path.write_text(USER_CAL)
    bus = OffsetBus({j.id: 1000 for j in cfg.joints})
    bus.read_positions = lambda ids: {i: 1000 for i in ids}      # reading ignores the offset
    out = []
    assert not jc.fix_wrap(bus, cfg, path, say=out.append)
    assert all(v == 0 for v in bus.ofs.values()) and path.read_text() == USER_CAL


def test_fix_wrap_saves_each_joint_and_survives_a_bus_error(cfg, tmp_path):
    # Real run 2026-12-17: shoulder_pan was re-centred, then shoulder_lift's EEPROM write lost its
    # reply and the tool crashed before saving: the servo and calib/joints.yaml disagreed.
    path = tmp_path / "joints.yaml"
    path.write_text(USER_CAL)
    old = load_config()
    raw = jc.yaml.safe_load(USER_CAL)["joints"]
    old.joints = [j.model_copy(update={k: raw[j.name][k] for k in ("offset_ticks", "sign", "min_deg", "max_deg")})
                  for j in old.joints]
    bus = OffsetBus({j.id: j.offset_ticks % 4096 for j in old.joints})
    second = old.joints[1].id
    real_write, fails = bus.write_homing_offset, {"left": 1}

    def flaky(i, v):
        if i == second and fails["left"]:
            fails["left"] -= 1
            raise jc.ServoBusError("write homing offset id=2 (addr 31): There is no status packet!")
        real_write(i, v)

    bus.write_homing_offset = flaky
    out = []
    assert not jc.fix_wrap(bus, cfg, path, say=out.append)
    assert bus.ofs[second] == 0, "the failed joint keeps its old offset"
    first = jc.yaml.safe_load(path.read_text())["joints"]["shoulder_pan"]
    assert first["offset_ticks"] != raw["shoulder_pan"]["offset_ticks"], "the done joint was saved"
    assert any("Re-run --fix-wrap" in line for line in out)

    # Re-running finishes the rest; the angles still match the arm.
    assert jc.fix_wrap(bus, cfg, path, say=out.append), out
    new = load_config()
    assert jc.apply_calibration(new, path)
    jm = JointMap(new.joints)
    read = bus.read_positions([j.id for j in new.joints])
    for j in new.joints:
        assert abs(jm.ticks_to_deg(j.name, read[j.id])) < 0.2, j.name


def test_travel_past_half_a_turn_from_zero_is_not_folded(cfg):
    # 2026-12-18: wrist_roll's zero pose was off-centre, its travel reached past 180 deg from it,
    # and the reading folded onto the other side: a real stop near +85 was saved as +162.
    mount = dict(MOUNT, wrist_roll=(2048, 1, (-215.0, 85.0)))
    _, _, res = calibrate(cfg, mount)
    r = next(r for r in res if r.name == "wrist_roll")
    lo, hi = r.range_deg
    assert abs(lo + 215) < 1 and abs(hi - 85) < 1
    assert any("zero pose was probably off" in n for n in r.notes)


def test_only_one_joint_is_recalibrated(cfg, tmp_path):
    path = tmp_path / "joints.yaml"
    path.write_text(USER_CAL)
    before = jc.yaml.safe_load(USER_CAL)["joints"]
    arm = Arm(cfg, MOUNT)
    cal = jc.Calibrator(arm.bus, cfg, arm.hand, say=lambda t: None, poll_s=0)
    res = cal.run("wrist_roll")
    assert [r.name for r in res] == ["wrist_roll"]
    jc.save_one(res[0], cal, path)
    after = jc.yaml.safe_load(path.read_text())["joints"]
    assert {n: v for n, v in after.items() if n != "wrist_roll"} == \
        {n: v for n, v in before.items() if n != "wrist_roll"}
    assert after["wrist_roll"]["offset_ticks"] == 2048 and after["wrist_roll"]["sign"] == 1
    assert path.read_text().startswith("# Written by")
