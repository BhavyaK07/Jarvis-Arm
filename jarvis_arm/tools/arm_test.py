"""First powered moves of the assembled arm, step by step, slowly.

Checks that the joint calibration is right BEFORE the app drives the arm on its own:

  1. bus + power: every servo answers, voltage and temperature are sane
  2. one joint at a time: each arm joint turns 10 deg; you confirm the gripper tip
     moved the way the kinematics predicts (a wrong sign shows up here, gently)
  3. gripper: opens a little and closes again
  4. named poses: home -> scan -> home at low speed, reporting the peak load per
     joint and where the kinematics thinks the tip is (check it with a ruler)
  5. contact stop (optional): you block the forearm with your hand; the arm must
     stop by itself instead of pushing

Every move uses the app's own controller (calibration, joint limits, overload halt,
stall guard). Ctrl-C at any point freezes the arm where it is.

Run (servos on 12 V, calib/joints.yaml from joint_calib, table clear around the arm):

    .venv/bin/python -m jarvis_arm.tools.arm_test --port /dev/ttyACM0
    .venv/bin/python -m jarvis_arm.tools.arm_test --only poses       # just one stage
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from typing import Callable

from ..arm.controller import ArmController, MoveResult
from ..arm.kinematics import ARM_JOINTS
from ..config import Config, load_config
from ..drivers.servo_bus import ServoBus

NUDGE_DEG = 10.0
NUDGE_DPS = 15.0
POSE_DPS = 30.0
PUSH_DPS = 10.0
PUSH_DEG = 30.0
PUSH_GUARD = {"elbow_flex": 25.0}
MIN_V, MAX_V = 11.0, 13.0
WARN_TEMP_C = 50.0
WARN_LOAD_PCT = 60.0
SAG_OK_DEG = 5.0           # stalled this close to the target = arrived (servo P-gain sag)
STAGES = ("bus", "joints", "gripper", "poses", "push")

Ask = Callable[[str], str]


class Stop(Exception):
    """The user answered 'no' or a check failed: stop here, arm held."""


def describe_motion(before, after) -> str:
    """'forward 3.1 cm, up 1.2 cm' for a tip move (base frame: +x forward, +y left, +z up)."""
    words = (("forward", "back"), ("left", "right"), ("up", "down"))
    parts = []
    for (pos, neg), d in zip(words, (after[i] - before[i] for i in range(3))):
        if abs(d) >= 0.01:
            parts.append(f"{pos if d > 0 else neg} {abs(d) * 100:.0f} cm")
    return ", ".join(parts) or "barely (under 1 cm)"


def yes(ask: Ask, prompt: str) -> bool:
    while True:
        a = ask(f"{prompt} [y/n] ").strip().lower()
        if a in ("y", "yes", ""):
            return True
        if a in ("n", "no"):
            return False


class ArmTest:
    def __init__(self, ctl: ArmController, cfg: Config, ask: Ask = input, out: Callable[[str], None] = print):
        self.ctl, self.cfg, self.ask, self.out = ctl, cfg, ask, out
        self.limits = {j.name: (j.min_deg, j.max_deg) for j in cfg.joints}
        self.warnings: list[str] = []

    # ----------------------------------------------------------- helpers
    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self.out(f"  WARNING: {msg}")

    def inside(self, name: str, deg: float) -> float:
        """Clamp a target into the joint's calibrated limits (just inside them)."""
        lo, hi = self.limits[name]
        return min(max(deg, lo + 0.5), hi - 0.5)

    def tip(self) -> list[float]:
        return self.ctl.tool_pose("tip")[0]

    def move(self, targets: dict[str, float], dps: float, **kw):
        """Move, tracking the peak load per joint. A joint that stalls just short of its
        target (gravity sag, a few deg) counts as arrived, with a warning."""
        peak: dict[str, float] = {}
        done = threading.Event()

        def watch():
            while not done.is_set():
                for n, t in self.ctl.telemetry().items():
                    peak[n] = max(peak.get(n, 0.0), abs(t.load_pct))
                time.sleep(0.05)
        w = threading.Thread(target=watch, daemon=True)
        w.start()
        try:
            res = self.ctl.move_joints(targets, speed_dps=dps, timeout_s=30.0, **kw)
        finally:
            done.set()
            w.join(timeout=1)
        if not res.ok and "stalled" in res.reason and not self.ctl.halted:
            q = self.ctl.joint_positions()
            short = max(abs(q[n] - d) for n, d in targets.items())
            if short <= SAG_OK_DEG:
                self.warn(f"settled {short:.1f} deg short of the target (gravity sag or a tight joint)")
                res = MoveResult(True)
        return res, peak

    def report_loads(self, peak: dict[str, float]) -> None:
        self.out("  peak load: " + "  ".join(f"{n} {v:.0f}%" for n, v in peak.items()))
        for n, v in peak.items():
            if v > WARN_LOAD_PCT and n != "gripper":
                self.warn(f"{n} reached {v:.0f}% load: something is binding or the joint is too tight")

    # ------------------------------------------------------------ stages
    def stage_bus(self) -> None:
        self.out("\n== 1. Bus and power ==")
        time.sleep(0.5)            # let the controller read telemetry once
        tel = self.ctl.telemetry()
        q = self.ctl.joint_positions()
        missing = [j.name for j in self.cfg.joints if j.name not in tel]
        if missing:
            raise Stop(f"no telemetry from {missing}")
        for j in self.cfg.joints:
            t = tel[j.name]
            flag = ""
            if not j.min_deg <= q[j.name] <= j.max_deg:
                flag = f"  <- outside its calibrated range {j.min_deg:.0f}..{j.max_deg:.0f}"
            self.out(f"  {j.name:13s} id {j.id}  {q[j.name]:7.1f} deg  {t.voltage_v:4.1f} V  "
                     f"{t.temp_c:3.0f} C  load {t.load_pct:+4.0f}%{flag}")
            if not MIN_V <= t.voltage_v <= MAX_V:
                raise Stop(f"{j.name} sees {t.voltage_v:.1f} V (want {MIN_V}-{MAX_V}): check the 12 V supply")
            if t.temp_c > WARN_TEMP_C:
                self.warn(f"{j.name} is already {t.temp_c:.0f} C")
        self.out("  Torque is ON: the arm is holding where it is.")

    def stage_joints(self) -> None:
        self.out("\n== 2. One joint at a time (10 deg each, slow) ==")
        self.out("  Watch the gripper tip. I'll say where it should go; answer n if it went another way.")
        for name in ARM_JOINTS:
            q = self.ctl.joint_positions()
            lo, hi = self.limits[name]
            start = self.inside(name, q[name])       # a joint resting past its limit returns to the limit
            step = -NUDGE_DEG if start > (lo + hi) / 2 else NUDGE_DEG   # toward the middle
            target = self.inside(name, start + step)
            before = self.tip()
            qs = [q[n] for n in ARM_JOINTS]
            qs[ARM_JOINTS.index(name)] = target
            predicted = self.ctl.kin.fk(qs, "tip")[0].tolist()
            if name == "wrist_roll":
                expect = "the gripper should spin about its own axis (tip stays put)"
            else:
                expect = f"the tip should move {describe_motion(before, predicted)}"
            self.ask(f"\n  {name} {q[name]:+.0f} -> {target:+.0f} deg: {expect}. Enter to move ")
            res, _ = self.move({name: target}, NUDGE_DPS, stall_guard=True)
            if not res.ok:
                raise Stop(f"{name} didn't get there: {res.reason}")
            if not yes(self.ask, "  Did it move that way?"):
                self.move({name: start}, NUDGE_DPS)
                raise Stop(f"{name} moved the wrong way: its sign in calib/joints.yaml is flipped. "
                           f"Re-run joint_calib (it moved back to where it started)")
            res, _ = self.move({name: start}, NUDGE_DPS, stall_guard=True)
            if not res.ok:
                raise Stop(f"{name} didn't get back: {res.reason}")

    def stage_gripper(self) -> None:
        self.out("\n== 3. Gripper ==")
        g = self.cfg.gripper
        closed = g.closed_deg
        q = self.ctl.joint_positions()["gripper"]
        target = self.inside("gripper", min(q + 30.0, g.open_deg))
        self.ask(f"  gripper {q:+.0f} -> {target:+.0f} deg: the moving jaw should OPEN. Enter to move ")
        res, _ = self.move({"gripper": target}, NUDGE_DPS * 2, stall_guard=True)
        if not res.ok:
            raise Stop(f"gripper didn't open: {res.reason}")
        if not yes(self.ask, "  Did it open?"):
            raise Stop("gripper sign is flipped: re-run joint_calib")
        self.ask(f"  closing to {closed:+.0f} deg (jaws just touching). Keep fingers out. Enter ")
        res, peak = self.move({"gripper": closed}, NUDGE_DPS * 2, stall_guard=True)
        got = self.ctl.joint_positions()["gripper"]
        self.out(f"  closed at {got:+.1f} deg (load {peak.get('gripper', 0):.0f}%)")
        if not res.ok and abs(got - closed) > 5:
            self.warn(f"gripper stopped {got - closed:+.0f} deg short of closed: {res.reason}")

    def stage_poses(self) -> None:
        self.out("\n== 4. Named poses (30 deg/s) ==")
        table = self.cfg.workspace.table_z_m
        for pose in ("home", "scan", "home"):
            vals = self.cfg.named_poses[pose]
            targets = dict(zip(ARM_JOINTS, vals))
            self.ask(f"\n  -> {pose}. Clear the table around the arm. Enter to move ")
            res, peak = self.move(targets, POSE_DPS, stall_guard=True)
            if not res.ok:
                raise Stop(f"move to {pose} failed: {res.reason}")
            q = self.ctl.joint_positions()
            err = max(abs(q[n] - targets[n]) for n in ARM_JOINTS)
            x, y, z = self.tip()
            self.out(f"  at {pose}: worst joint error {err:.1f} deg; tip (kinematics) "
                     f"{x * 100:.0f} cm forward, {y * 100:+.0f} cm left, {(z - table) * 100:.0f} cm above the table")
            self.report_loads(peak)
            if pose == "scan":
                a = self.ask("  Measure the gripper tip's height above the table (cm), or Enter to skip: ").strip()
                try:
                    measured = float(a)
                except ValueError:
                    continue
                off = measured - (z - table) * 100
                self.out(f"  measured {measured:.1f} cm vs predicted {(z - table) * 100:.1f} cm ({off:+.1f} cm)")
                if abs(off) > 2.0:
                    self.warn(f"tip height off by {off:+.1f} cm at scan: check the zero pose in joint_calib "
                              f"(shoulder_lift / elbow_flex offsets), or the table height in the config")

    def stage_push(self) -> None:
        self.out("\n== 5. Contact stop ==")
        if not yes(self.ask, "  Test that the arm stops when blocked? (you rest a hand against the forearm)"):
            return
        q = self.ctl.joint_positions()
        lo, hi = self.limits["elbow_flex"]
        q["elbow_flex"] = self.inside("elbow_flex", q["elbow_flex"])
        step = PUSH_DEG if q["elbow_flex"] + PUSH_DEG <= hi else -PUSH_DEG
        before = self.tip()
        qs = [q[n] for n in ARM_JOINTS]
        qs[ARM_JOINTS.index("elbow_flex")] += step
        way = describe_motion(before, self.ctl.kin.fk(qs, "tip")[0].tolist())
        self.ask(f"  The forearm will move slowly ({way}). Put a flat hand in its way, a few cm from it,\n"
                 f"  and hold still (don't push). Enter to start ")
        res, peak = self.move({"elbow_flex": q["elbow_flex"] + step}, PUSH_DPS,
                              guard_load_pct=PUSH_GUARD, stall_guard=True)
        if res.contact:
            self.out(f"  stopped by itself: {res.reason}  (good)")
        elif res.ok:
            self.warn("it went all the way: either it never touched your hand, or the contact guard "
                      f"didn't notice (peak elbow load {peak.get('elbow_flex', 0):.0f}%)")
        else:
            self.warn(f"move ended without a contact stop: {res.reason}")
        if self.ctl.halted:
            self.ctl.resume()
        self.ask("  Take your hand away. Enter to move back ")
        res, _ = self.move({"elbow_flex": q["elbow_flex"]}, NUDGE_DPS, stall_guard=True)
        if not res.ok:
            raise Stop(f"couldn't move back: {res.reason}")

    def run(self, stages=STAGES) -> bool:
        ok = True
        try:
            for s in stages:
                getattr(self, f"stage_{s}")()
        except Stop as e:
            ok = False
            self.out(f"\nSTOPPED: {e}")
        self.out("\n" + ("All stages done." if ok else "Not finished."))
        for w in self.warnings:
            self.out(f"  - {w}")
        return ok and not self.warnings


def finish(ctl: ArmController, ask: Ask) -> None:
    """Hold, or relax torque with the user supporting the arm."""
    a = ask("\nEnter = keep holding and exit (torque stays on)   r = relax all servos (HOLD THE ARM: it drops) ")
    ctl.shutdown(release_torque=a.strip().lower() == "r")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="servo adapter serial port (default: config servo_bus.port)")
    ap.add_argument("--only", nargs="+", choices=STAGES, help="run just these stages (bus always runs)")
    a = ap.parse_args(argv)

    from ..drivers.servo_bus import FeetechServoBus, ServoBusError
    from .joint_calib import CALIB_PATH, CalibrationError, apply_calibration
    cfg = load_config()
    try:
        have_cal = apply_calibration(cfg)
    except CalibrationError as e:
        print(f"Calibration not safe to drive with: {e}")
        return 2
    if not have_cal:
        print(f"No joint calibration at {CALIB_PATH}. Run first:\n"
              f"  .venv/bin/python -m jarvis_arm.tools.joint_calib --port {a.port or cfg.servo_bus.port}")
        return 2
    bus: ServoBus = FeetechServoBus(a.port or cfg.servo_bus.port, cfg.servo_bus.baudrate)
    ctl = ArmController(bus, cfg)
    print("Starting: torque turns on and the arm holds its current pose (it should NOT move).")
    try:
        ctl.start()
    except (ServoBusError, RuntimeError) as e:
        print(f"Couldn't start: {e}")
        return 1
    stages = ("bus", *[s for s in STAGES if s != "bus" and (not a.only or s in a.only)])
    t = ArmTest(ctl, cfg)
    try:
        ok = t.run(stages)
    except (KeyboardInterrupt, EOFError):
        ctl.halt("Ctrl-C")
        print("\nCtrl-C: arm frozen where it is.")
        ok = False
    try:
        finish(ctl, input)
    except (KeyboardInterrupt, EOFError):
        ctl.shutdown(release_torque=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
