"""Make the arm wave (for photos and demos).

The arm raises itself upright with the elbow slightly bent and the jaw open like a hand,
then waves by tipping the wrist back and forth (wrist_flex) with a small sway of the base,
and lowers back to home. wrist_roll is never commanded: it stays wherever it already is.

Photograph it from the SIDE (square to the arm's swing plane), roughly level with the
gripper; from the front the wrist swings toward and away from the camera and the wave
doesn't show.

    .venv/bin/python -m jarvis_arm.tools.wave --sim                       # watch it in MuJoCo (no hardware)
    .venv/bin/python -m jarvis_arm.tools.wave --sim --photo logs/wave.png # sim render for a portfolio
    .venv/bin/python -m jarvis_arm.tools.wave --port /dev/tty.usbmodemXXXX         # real arm
    .venv/bin/python -m jarvis_arm.tools.wave --port /dev/tty.usbmodemXXXX --hold  # freeze mid-wave for a photo

On the real arm it uses calib/joints.yaml and the app's controller (joint limits, stall
guard, overload and temperature halts). It refuses to move if any joint reads outside its
calibrated range. Ctrl-C freezes the arm where it is.
"""
from __future__ import annotations

import argparse
import sys
import time

from ..arm.controller import ArmController, MoveResult
from ..config import Config, load_config

# Raised pose: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex (degrees, sim convention).
RAISED = {"shoulder_pan": 0.0, "shoulder_lift": -45.0, "elbow_flex": -20.0, "wrist_flex": -5.0}
WRIST_BACK, WRIST_FORWARD = -35.0, 25.0     # wrist_flex at each end of a wave
PAN_SWAY_DEG = 8.0                          # base turns a little with each swing
HAND_OPEN_DEG = 60.0                        # gripper open = an open hand
TRAVEL_DPS = 30.0                           # getting into and out of the pose
WAVE_DPS = 80.0                             # the waving itself
# How far past its software limits a joint may read before we refuse to move.
# The limits are clamped to the sim's ranges, so a real joint can rest a bit beyond them
# (the folded SO-101 sits at shoulder_lift ~ -110 on its back stop). That is harmless. The
# danger is a WRAPPED reading (the joint is really at the other end), which can only land in
# the gap of the circle the joint can't reach. A joint with a wide gap (shoulder_lift: 160 deg)
# gets a generous margin; one that turns almost a full circle (wrist_roll: 41 deg gap) doesn't.
WIDE_GAP_DEG = 90.0
SLACK_WIDE_DEG, SLACK_TIGHT_DEG = 15.0, 3.0


def range_slack(j) -> float:
    gap = 360.0 - (j.max_deg - j.min_deg)
    return SLACK_WIDE_DEG if gap >= WIDE_GAP_DEG else SLACK_TIGHT_DEG


def out_of_range(ctl: ArmController, cfg: Config) -> list[str]:
    """Joints whose present reading is too far outside their limits (a bad calibration or a
    wrapped reading: driving from there can take a joint the long way round)."""
    pos = ctl.joint_positions()
    bad = []
    for j in cfg.joints:
        p, s = pos.get(j.name), range_slack(j)
        if p is not None and not (j.min_deg - s <= p <= j.max_deg + s):
            bad.append(f"{j.name} reads {p:.1f} deg, outside [{j.min_deg:.0f}, {j.max_deg:.0f}] "
                       f"by more than {s:.0f} deg")
    return bad


def wave(ctl: ArmController, cfg: Config, waves: int = 3, hold=None, say=print) -> MoveResult:
    """Raise the arm, wave `waves` times, and go home.

    hold: optional callable run at the peak of the first swing with the arm frozen there
    (e.g. wait for Enter while you take a photo)."""
    bad = out_of_range(ctl, cfg)
    if bad:
        return MoveResult(False, "refusing to move: " + "; ".join(bad) + ". Re-run joint_calib for that joint.")

    def go(targets: dict[str, float], dps: float, what: str) -> MoveResult:
        res = ctl.move_joints(targets, speed_dps=dps, stall_guard=True)
        if not res.ok:
            say(f"stopped while {what}: {res.reason}")
        return res

    res = go(RAISED, TRAVEL_DPS, "raising the arm")
    if not res.ok:
        return res
    res = go({"gripper": HAND_OPEN_DEG}, TRAVEL_DPS, "opening the hand")
    if not res.ok:
        return res
    for i in range(waves):
        for wrist, pan in ((WRIST_BACK, PAN_SWAY_DEG), (WRIST_FORWARD, -PAN_SWAY_DEG)):
            res = go({"wrist_flex": wrist, "shoulder_pan": pan}, WAVE_DPS, f"waving ({i + 1}/{waves})")
            if not res.ok:
                return res
            if hold is not None and i == 0 and wrist == WRIST_BACK:
                hold()
                hold = None
    res = go(RAISED, WAVE_DPS, "settling")
    if not res.ok:
        return res
    home = dict(zip([j.name for j in cfg.arm_joints], cfg.named_poses["home"]))
    home.pop("wrist_roll", None)              # home without turning the wrist
    res = go(home, TRAVEL_DPS, "going home")
    if not res.ok:
        return res
    ctl.set_gripper(cfg.gripper.open_deg * 0.3, speed_dps=TRAVEL_DPS)
    return MoveResult(True, f"waved {waves} times")


# ----------------------------------------------------------------------------- sim
def run_sim(cfg: Config, waves: int, photo: str | None) -> int:
    from ..drivers.sim import SimServoBus, SimWorld

    cfg.mode = "sim"
    cfg.sim.objects = []
    world = SimWorld(cfg)
    world.start()
    ctl = ArmController(SimServoBus(world, cfg), cfg)
    ctl.start()
    time.sleep(0.3)
    hold = (lambda: _render(world, photo)) if photo else None
    try:
        res = wave(ctl, cfg, waves, hold=hold)
        print(res.reason or ("done" if res.ok else "failed"))
        return 0 if res.ok else 1
    finally:
        ctl.shutdown()
        world.stop()


def _render(world, path: str) -> None:
    """Side view of the arm, the angle that shows the wave."""
    import mujoco
    from PIL import Image

    time.sleep(0.15)                          # let the wrist settle at the end of the swing
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 255.0, -10.0, 0.8
    cam.lookat[:] = (0.05, 0.0, 0.27)
    with mujoco.Renderer(world.model, 960, 960) as r:
        with world.lock:
            r.update_scene(world.data, camera=cam)
        Image.fromarray(r.render()).save(path)
    print(f"saved {path}")


# ------------------------------------------------------------------------ hardware
def run_hardware(cfg: Config, port: str | None, waves: int, hold: bool) -> int:
    from ..drivers.servo_bus import FeetechServoBus, ServoBusError
    from .joint_calib import CALIB_PATH, CalibrationError, apply_calibration

    try:
        if not apply_calibration(cfg):
            print(f"No joint calibration at {CALIB_PATH}. Run joint_calib first.")
            return 2
    except CalibrationError as e:
        print(f"Calibration not safe to drive with: {e}")
        return 2
    ctl = ArmController(FeetechServoBus(port or cfg.servo_bus.port, cfg.servo_bus.baudrate), cfg)
    print("Starting: torque turns on and the arm holds its current pose.")
    try:
        ctl.start()
    except (ServoBusError, RuntimeError) as e:
        print(f"Couldn't start: {e}")
        return 1
    bad = out_of_range(ctl, cfg)
    if bad:
        print("Not moving:\n  " + "\n  ".join(bad))
        ctl.shutdown()
        return 2
    print("Clear the space around the arm (it rises to about 50 cm). Ctrl-C freezes it.")
    if input("Wave? [y/n] ").strip().lower() not in ("y", "yes", ""):
        ctl.shutdown()
        return 0
    pause = (lambda: input("Holding mid-wave for your photo. Enter to carry on... ")) if hold else None
    try:
        res = wave(ctl, cfg, waves, hold=pause)
        print(res.reason or ("done" if res.ok else "failed"))
        ok = res.ok
    except (KeyboardInterrupt, EOFError):
        ctl.halt("Ctrl-C")
        print("\nCtrl-C: arm frozen where it is.")
        ok = False
    try:
        a = input("\nEnter = keep holding and exit   r = relax all servos (HOLD THE ARM: it drops) ")
        ctl.shutdown(release_torque=a.strip().lower() == "r")
    except (KeyboardInterrupt, EOFError):
        ctl.shutdown(release_torque=False)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="run in the MuJoCo simulation instead of the real arm")
    ap.add_argument("--port", help="servo adapter serial port (default: config servo_bus.port)")
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--hold", action="store_true", help="real arm: freeze mid-wave until Enter (for a photo)")
    ap.add_argument("--photo", help="sim: save a side-view render mid-wave to this PNG")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.sim:
        return run_sim(cfg, a.waves, a.photo)
    return run_hardware(cfg, a.port, a.waves, a.hold)


if __name__ == "__main__":
    sys.exit(main())
