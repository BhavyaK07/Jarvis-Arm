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
        for target in (lo, hi, self.rest[name]):         # sweep both end stops, then back
            self.pose[name] = target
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
