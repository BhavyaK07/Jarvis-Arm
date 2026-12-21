"""Joint calibration: make the real arm's joint angles mean the same as the sim's.

The sim (and all the kinematics) use the SO-101 "new calibration" convention:
joint angle 0 = the MIDDLE of each joint's travel (gripper: its lowest angle,
-10 deg, = jaw tips touching),
and each joint turns a fixed way for +angle. A real servo only reports a raw
tick 0..4095, and where that tick sits depends on how its horn was mounted.
This tool finds, per joint:

    offset_ticks   the raw tick when the joint is at angle 0
    sign           +1 if the ticks grow when the joint turns the sim's + way, else -1
    min/max_deg    how far the joint really moves (the 3D-printed parts stop it)

and writes them to calib/joints.yaml. The app applies that file on the real arm.

Run it (servos powered with 12 V, IDs 1-6 already set, torque is kept OFF):

    .venv/bin/python -m jarvis_arm.tools.joint_calib --port /dev/cu.usbmodemXXXX
    .venv/bin/python -m jarvis_arm.tools.joint_calib --port ... --check     # live angles

Before it asks for each pose it saves a picture of that pose, rendered from the
sim, to logs/calib/ (open them next to the arm). It never writes to the servos'
memory: everything lives in calib/joints.yaml, so re-running it is harmless.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

import yaml

from ..config import Config, JointCfg, load_config
from ..drivers.servo_bus import TICKS_PER_REV, ServoBus, ServoBusError

DEG_PER_TICK = 360.0 / TICKS_PER_REV
CALIB_PATH = Path(__file__).resolve().parents[2] / "calib" / "joints.yaml"
PICTURES = Path("logs/calib")

SIGN_TICKS = 120            # move this far (~10 deg) before deciding which way is +
LIMIT_MARGIN_DEG = 3.0      # keep this far inside the measured end stops
ZERO_SAMPLES = 10
MIN_VOLTS, MAX_VOLTS = 10.5, 13.5
SHOW_DEG = 30.0             # the "which way is +" picture turns the joint this much
GRIPPER = "gripper"
WRAP_NOTE = "its travel crosses the servo's 4095->0 wrap point"
MID_TICK = TICKS_PER_REV // 2
SHIFT_TOL_TICKS = 12        # the arm may settle a little while the offset is written


class CalibrationError(ValueError):
    """calib/joints.yaml exists but the arm must not move with it."""


def unwrap(ticks: int, ref: int) -> int:
    """Signed tick distance from ref, through the shorter way round (handles the
    4095 -> 0 jump when a joint's travel crosses the servo's wrap point)."""
    return (ticks - ref + TICKS_PER_REV // 2) % TICKS_PER_REV - TICKS_PER_REV // 2


@dataclass
class JointResult:
    name: str
    ref_ticks: int                 # raw tick in the reference (zero-picture) pose
    ref_deg: float = 0.0           # the sim angle of that pose (gripper: closed = its min angle)
    sign: int = 1
    lo_ticks: int = 0              # measured end stops, relative to ref_ticks (unwrapped)
    hi_ticks: int = 0
    notes: list[str] = field(default_factory=list)

    def deg(self, rel_ticks: int) -> float:
        return self.ref_deg + self.sign * rel_ticks * DEG_PER_TICK

    @property
    def offset_ticks(self) -> int:
        """Raw tick at joint angle 0 (what the driver's JointMap uses)."""
        return round(self.ref_ticks - self.sign * self.ref_deg / DEG_PER_TICK)

    @property
    def range_deg(self) -> tuple[float, float]:
        a, b = self.deg(self.lo_ticks), self.deg(self.hi_ticks)
        return min(a, b), max(a, b)


class Calibrator:
    """The calibration steps, separate from the terminal so they can be tested
    with a fake bus. `wait(prompt, poll)` shows the prompt and calls poll()
    repeatedly until the user presses Enter (or poll() returns True)."""

    def __init__(self, bus: ServoBus, cfg: Config, wait: Callable[[str, Callable[[], bool]], None],
                 say: Callable[[str], None] = print, show: Callable[[str, dict], str | None] | None = None,
                 poll_s: float = 0.02):
        self.bus, self.cfg, self.wait, self.say, self.show = bus, cfg, wait, say, show
        self.poll_s = poll_s
        self.joints = cfg.joints
        self.ids = {j.name: j.id for j in self.joints}

    # ------------------------------------------------------------ steps
    def check_bus(self) -> bool:
        missing = [f"{j.name} (id {j.id})" for j in self.joints if not self.bus.ping(j.id)]
        if missing:
            self.say(f"No reply from: {', '.join(missing)}. Check the 12 V supply, the cables, and "
                     f"that the IDs were set (servo_setup).")
            return False
        self.bus.set_torque(list(self.ids.values()), False)
        tel = self.bus.read_telemetry(list(self.ids.values()))
        bad = [f"{j.name} {tel[j.id].voltage_v:.1f} V" for j in self.joints
               if not MIN_VOLTS <= tel[j.id].voltage_v <= MAX_VOLTS]
        if bad:
            self.say(f"Supply voltage looks wrong: {', '.join(bad)} (want {MIN_VOLTS}-{MAX_VOLTS} V).")
            return False
        self.say("All 6 servos answer, torque is OFF (the arm is limp: hold it).")
        return True

    def _read(self) -> dict[str, int]:
        pos = self.bus.read_positions(list(self.ids.values()))
        return {n: pos[i] for n, i in self.ids.items()}

    def record_zero(self, only: str | None = None) -> dict[str, int]:
        pic = self._picture("zero_pose", {})
        what = (f"Put ONLY {only} like the zero picture: the MIDDLE of its travel"
                + (" (jaws CLOSED)" if only == GRIPPER else "") if only else
                "Pose the arm like the zero picture: every joint in the MIDDLE of its travel, jaws CLOSED")
        self.wait(what + (f"  ({pic})" if pic else "") + ". Hold it still, then press Enter.",
                  lambda: False)
        sums = {n: 0 for n in self.ids}
        first = self._read()
        for _ in range(ZERO_SAMPLES):
            for n, t in self._read().items():
                sums[n] += unwrap(t, first[n])
            time.sleep(self.poll_s)
        return {n: (first[n] + round(sums[n] / ZERO_SAMPLES)) % TICKS_PER_REV for n in self.ids}

    def record_joint(self, name: str, zero: int) -> JointResult:
        """Which way is +, then the end stops. The user moves only this joint."""
        sim = next(j for j in self.joints if j.name == name)
        res = JointResult(name, zero, ref_deg=sim.min_deg if name == GRIPPER else 0.0)
        pic = self._picture(f"{name}_plus", {name: res.ref_deg + SHOW_DEG})
        state = {"lo": 0, "hi": 0, "sign": 0}

        def watch_sign() -> bool:
            d = unwrap(self._read()[name], zero)
            if abs(d) >= SIGN_TICKS:
                state["sign"] = 1 if d > 0 else -1
                return True
            time.sleep(self.poll_s)
            return False

        self.wait(f"[{name}] Slowly move ONLY this joint the way the picture shows "
                  f"(+{SHOW_DEG:.0f} deg){f'  ({pic})' if pic else ''}.", watch_sign)
        if state["sign"] == 0:
            res.notes.append("never saw it move: sign assumed +1 - redo this joint")
            state["sign"] = 1
        res.sign = state["sign"]

        # Follow the joint step by step instead of comparing each reading to the zero pose the
        # short way round: that folded any travel past 180 deg from zero onto the other side
        # (wrist_roll 2026-12-18: a stop near +85 was saved as +162).
        first = self._read()[name]
        track = {"raw": first, "d": unwrap(first, zero)}

        def watch_range() -> bool:
            raw = self._read()[name]
            track["d"] += unwrap(raw, track["raw"])
            track["raw"] = raw
            d = track["d"]
            state["lo"], state["hi"] = min(state["lo"], d), max(state["hi"], d)
            time.sleep(self.poll_s)
            return False

        ends = "fully OPEN, then fully closed" if name == GRIPPER else "to BOTH ends of its travel"
        self.wait(f"[{name}] Now move it {ends}, gently, until it stops. Press Enter when done.",
                  watch_range)
        res.lo_ticks, res.hi_ticks = state["lo"], state["hi"]
        return res

    # ------------------------------------------------------------ result
    def limits(self, res: JointResult) -> tuple[float, float]:
        """Measured travel minus a margin, never beyond the sim's own limits."""
        sim = next(j for j in self.joints if j.name == res.name)
        lo, hi = res.range_deg
        return (round(max(lo + LIMIT_MARGIN_DEG, sim.min_deg), 1),
                round(min(hi - LIMIT_MARGIN_DEG, sim.max_deg), 1))

    def review(self, res: JointResult) -> None:
        """Flag results that point at a mistake, in words the user can act on."""
        sim = next(j for j in self.joints if j.name == res.name)
        lo, hi = res.range_deg
        if hi - lo < 30:
            res.notes.append(f"only {hi - lo:.0f} deg of travel measured - was it moved to both ends?")
        if res.name != GRIPPER and sim.min_deg < 0 < sim.max_deg:
            # zero should sit mid-travel: a big imbalance means the zero pose was off
            mid = (lo + hi) / 2
            if abs(mid) > 15:
                res.notes.append(f"travel is {lo:.0f}..{hi:.0f} deg, centred at {mid:+.0f}: the zero "
                                 f"pose was probably off by about {mid:+.0f} deg for this joint")
        if res.name == GRIPPER and lo < res.ref_deg - 5:
            res.notes.append(f"closes {res.ref_deg - lo:.0f} deg past the zero picture: were the jaws "
                             f"really closed then?")
        span = (res.hi_ticks - res.lo_ticks)
        if span >= TICKS_PER_REV - 2 * SIGN_TICKS:
            res.notes.append("travel covers almost a full turn: readings may be ambiguous")
        # the driver clamps ticks to 0..4095: a travel crossing the wrap point can't be commanded
        a, b = res.ref_ticks + res.lo_ticks, res.ref_ticks + res.hi_ticks
        if a < 0 or b > TICKS_PER_REV - 1:
            res.notes.append(f"{WRAP_NOTE} (ticks {a}..{b}). The arm can't drive across it. Fix: "
                             f"python -m jarvis_arm.tools.joint_calib --fix-wrap --port <your port>")

    def run(self, only: str | None = None) -> list[JointResult]:
        """All joints, or just `only` (the others aren't touched)."""
        if not self.check_bus():
            return []
        if only:
            self.say(f"Calibrating only {only}. Leave the other joints wherever they are.")
        zero = self.record_zero(only)
        self.say("Zero recorded: " + ", ".join(f"{n} {t}" for n, t in zero.items() if not only or n == only))
        out = []
        for j in self.joints:
            if only and j.name != only:
                continue
            r = self.record_joint(j.name, zero[j.name])
            self.review(r)
            lo, hi = self.limits(r)
            self.say(f"  {j.name}: sign {r.sign:+d}, travel {r.range_deg[0]:.0f}..{r.range_deg[1]:.0f} deg "
                     f"-> limits {lo}..{hi}" + "".join(f"\n    ! {n}" for n in r.notes))
            out.append(r)
        return out

    def _picture(self, tag: str, q_deg: dict[str, float]) -> str | None:
        """Render the zero pose, with the joints in q_deg changed. Jaws closed."""
        if not self.show:
            return None
        grip = next((j.min_deg for j in self.joints if j.name == GRIPPER), 0.0)
        return self.show(tag, {GRIPPER: grip, **q_deg})


# ------------------------------------------------------------------ files
def save(results: list[JointResult], cal: Calibrator, path: Path = CALIB_PATH, port: str = "") -> Path:
    data = {"calibrated": date.today().isoformat(), "port": port, "joints": {}}
    for r in results:
        lo, hi = cal.limits(r)
        data["joints"][r.name] = {"offset_ticks": r.offset_ticks, "sign": r.sign, "min_deg": lo, "max_deg": hi}
        if r.notes:
            data["joints"][r.name]["notes"] = r.notes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Written by jarvis_arm.tools.joint_calib. Real-arm joint calibration:\n"
                    "# offset_ticks = raw tick at joint angle 0 (sim convention), sign = tick\n"
                    "# direction for +angle, limits = measured travel minus 3 deg.\n"
                    + yaml.safe_dump(data, sort_keys=False))
    return path


def save_one(res: JointResult, cal: Calibrator, path: Path = CALIB_PATH) -> Path:
    """Replace one joint's entry in an existing calibration file; the others stay as they are."""
    data = yaml.safe_load(path.read_text())
    lo, hi = cal.limits(res)
    entry = {"offset_ticks": res.offset_ticks, "sign": res.sign, "min_deg": lo, "max_deg": hi}
    if res.notes:
        entry["notes"] = res.notes
    data["joints"][res.name] = entry
    header = "".join(line + "\n" for line in path.read_text().splitlines() if line.startswith("#"))
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))
    return path


def tick_range(offset_ticks: int, sign: int, min_deg: float, max_deg: float) -> tuple[float, float]:
    """Raw ticks at the two joint limits (unclipped, low first)."""
    a = offset_ticks + sign * min_deg / DEG_PER_TICK
    b = offset_ticks + sign * max_deg / DEG_PER_TICK
    return min(a, b), max(a, b)


def crosses_wrap(offset_ticks: int, sign: int, min_deg: float, max_deg: float) -> bool:
    lo, hi = tick_range(offset_ticks, sign, min_deg, max_deg)
    return lo < 0 or hi > TICKS_PER_REV - 1


def apply_calibration(cfg: Config, path: Path = CALIB_PATH) -> bool:
    """Overwrite cfg.joints' offset/sign/limits with calib/joints.yaml. False if
    there is no calibration file (the real arm then must NOT move). Raises
    CalibrationError if a joint's range crosses the servo's wrap point: the
    driver can't command across it and readings jump by 360 deg there."""
    if not path.exists():
        return False
    data = yaml.safe_load(path.read_text()) or {}
    cal = data.get("joints", {})
    joints = []
    for j in cfg.joints:
        c = cal.get(j.name)
        if c is None:
            raise ValueError(f"{path}: no calibration for joint {j.name}; run joint_calib again")
        joints.append(JointCfg(name=j.name, id=j.id, offset_ticks=int(c["offset_ticks"]), sign=int(c["sign"]),
                               min_deg=float(c["min_deg"]), max_deg=float(c["max_deg"])))
    bad = [j.name for j in joints if crosses_wrap(j.offset_ticks, j.sign, j.min_deg, j.max_deg)]
    if bad:
        raise CalibrationError(f"{', '.join(bad)}: travel crosses the servo's 4095->0 wrap point, so the arm "
                               f"can't be driven safely. Fix: python -m jarvis_arm.tools.joint_calib --fix-wrap --port <your port>")
    cfg.joints = joints
    return True


# ------------------------------------------------------------------ wrap fix
def _norm_offset(v: int) -> int:
    """Into the register's -2047..2047 (offsets are modulo one turn)."""
    v = (v + MID_TICK) % TICKS_PER_REV - MID_TICK
    return max(-2047, v)


def _shifted(before: int, after: int, shift: int) -> bool:
    """after == before - shift, modulo one turn, within the tolerance."""
    return abs(unwrap(after, before - shift)) <= SHIFT_TOL_TICKS


def fix_wrap(bus, cfg: Config, path: Path = CALIB_PATH, say: Callable[[str], None] = print) -> bool:
    """Re-centre every joint whose calibrated range crosses the wrap point, by writing
    the servo's homing offset (EEPROM) so the middle of its range reads tick 2048, and
    update calib/joints.yaml to match. Torque off; the arm must not move meanwhile.

    The STS3215 reports position = actual - homing offset (LeRobot relies on this).
    Each write is checked by reading the position before and after; if the servo
    turns out to use the other sign, it is rewritten the other way."""
    data = yaml.safe_load(path.read_text())
    cal = data.get("joints", {})
    ids = {j.name: j.id for j in cfg.joints}
    bus.set_torque(list(ids.values()), False)
    fixed = []
    for name, c in cal.items():
        off, sign, lo_d, hi_d = int(c["offset_ticks"]), int(c["sign"]), float(c["min_deg"]), float(c["max_deg"])
        if not crosses_wrap(off, sign, lo_d, hi_d):
            continue
        lo, hi = tick_range(off, sign, lo_d, hi_d)
        shift = round((lo + hi) / 2) - MID_TICK      # readings must drop by this much
        i = ids[name]
        cur = bus.read_homing_offset(i)
        before = bus.read_positions([i])[i]
        ok = False
        try:
            for direction in (1, -1):
                bus.write_homing_offset(i, _norm_offset(cur + direction * shift))
                time.sleep(0.05)
                after = bus.read_positions([i])[i]
                if _shifted(before, after, shift):
                    ok = True
                    break
        except ServoBusError as e:
            say(f"  {name}: {e}")
            after = None
        if not ok:
            try:
                bus.write_homing_offset(i, cur)
                say(f"  {name}: not changed (offset back to {cur}). The reading went {before} -> {after}, "
                    f"wanted {(before - shift) % TICKS_PER_REV}. Was the arm moving? Re-run --fix-wrap: "
                    f"joints already done are saved and skipped.")
            except ServoBusError as e:
                say(f"  {name}: couldn't put the old offset ({cur}) back either: {e}\n"
                    f"  STOP: don't drive the arm. Send this output; calib/joints.yaml is NOT valid for {name}.")
            return False
        c["offset_ticks"] = off - shift
        c["notes"] = [n for n in c.get("notes", []) if WRAP_NOTE not in n] + [
            f"homing offset written {date.today().isoformat()}: range re-centred on tick 2048"]
        # Save after EVERY joint: the servo's EEPROM now disagrees with the old file.
        header = "".join(line + "\n" for line in path.read_text().splitlines() if line.startswith("#"))
        path.write_text(header + yaml.safe_dump(data, sort_keys=False))
        say(f"  {name}: re-centred (readings shifted by {-shift:+d} ticks, now "
            f"{before} -> {after}; offset_ticks {off} -> {off - shift}) - saved")
        fixed.append(name)
    say(f"Re-centred: {', '.join(fixed)}." if fixed else "No joint crosses the wrap point: nothing to do.")
    return True


# ------------------------------------------------------------------ pictures
def sim_pictures(cfg: Config, out_dir: Path = PICTURES) -> Callable[[str, dict], str | None]:
    """Render a pose from the sim (side view of the arm) and return the PNG path.
    Returns a no-op if MuJoCo isn't installed."""
    try:
        import mujoco
        import numpy as np
        from PIL import Image

        from ..drivers.sim import SimWorld
    except ImportError:
        return lambda tag, q: None
    c = cfg.model_copy(deep=True)
    c.mode, c.sim.objects = "sim", []
    world = SimWorld(c)
    m = world.model
    out_dir.mkdir(parents=True, exist_ok=True)

    def show(tag: str, q_deg: dict) -> str | None:
        d = mujoco.MjData(m)
        for j in cfg.joints:
            d.qpos[m.joint(j.name).qposadr[0]] = np.radians(q_deg.get(j.name, 0.0))
        mujoco.mj_forward(m, d)
        views = []
        for az, el in ((90, -15), (150, -25)):       # from the robot's left side, and a 3/4 view
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0.12, 0.0, 0.15)
            cam.distance, cam.azimuth, cam.elevation = 0.75, az, el
            r = mujoco.Renderer(m, 400, 400)
            r.update_scene(d, cam)
            views.append(r.render())
            r.close()
        path = out_dir / f"{tag}.png"
        Image.fromarray(np.hstack(views)).save(path)
        return str(path)
    return show


# ------------------------------------------------------------------ terminal
_lines: "queue.Queue[str]" = queue.Queue()
_reader: threading.Thread | None = None


def terminal_wait(prompt: str, poll: Callable[[], bool]) -> None:
    """Print the prompt; keep calling poll() until it returns True or Enter is
    pressed. One stdin reader for the whole run: a reader per prompt would be
    left waiting when poll() ends a step, and swallow the next Enter."""
    global _reader
    if _reader is None:
        _reader = threading.Thread(target=lambda: [_lines.put(ln) for ln in sys.stdin], daemon=True)
        _reader.start()
    while not _lines.empty():               # Enter pressed early, during the last step
        _lines.get_nowait()
    print("\n" + prompt, flush=True)
    while True:
        if poll():
            print("  ok", flush=True)
            return
        try:
            _lines.get(timeout=0.005)
            return
        except queue.Empty:
            pass


def live_check(bus: ServoBus, cfg: Config) -> None:
    """Torque off; print every joint's angle (sim convention) as you move the arm.
    Compare against the sim: same pose, same numbers."""
    from ..arm.kinematics import JointMap
    jm = JointMap(cfg.joints)
    bus.set_torque(jm.ids, False)
    print("Torque OFF. Move the arm by hand; Ctrl-C to stop.\n" + "  ".join(f"{n:>13s}" for n in jm.names))
    try:
        while True:
            pos = bus.read_positions(jm.ids)
            cells = []
            for j in cfg.joints:
                deg = jm.ticks_to_deg(j.name, pos[j.id])
                flag = "!" if not j.min_deg <= deg <= j.max_deg else " "
                cells.append(f"{deg:12.1f}{flag}")
            print("\r" + "  ".join(cells), end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", help="servo adapter serial port (default: config servo_bus.port)")
    ap.add_argument("--check", action="store_true", help="print live joint angles using calib/joints.yaml")
    ap.add_argument("--no-pictures", action="store_true", help="don't render pose pictures from the sim")
    ap.add_argument("--fix-wrap", action="store_true",
                    help="re-centre joints whose range crosses the 4095->0 wrap (writes servo EEPROM)")
    ap.add_argument("--out", type=Path, default=CALIB_PATH)
    ap.add_argument("--only", choices=[j.name for j in load_config().joints],
                    help="re-calibrate just this joint; the others in the file stay as they are")
    a = ap.parse_args(argv)

    from ..drivers.servo_bus import FeetechServoBus, ServoBusError
    cfg = load_config()
    port = a.port or cfg.servo_bus.port
    bus = FeetechServoBus(port, cfg.servo_bus.baudrate)
    try:
        bus.open()
    except ServoBusError as e:
        hint = "" if a.port else " (no --port given, so this is the config default; on a Mac use --port /dev/cu.usbmodem...)"
        print(f"Can't open the servo adapter at {port}{hint}: {e}")
        return 1
    try:
        if a.fix_wrap:
            if not a.out.exists():
                print(f"No {a.out} yet: run without --fix-wrap first.")
                return 1
            input("Torque goes OFF: rest the arm on its stops (folded) so it can't move, "
                  "then press Enter. ")
            return 0 if fix_wrap(bus, cfg, a.out) else 1
        if a.check:
            try:
                have_cal = apply_calibration(cfg, a.out)
            except CalibrationError as e:
                print(f"{e}\nRun --fix-wrap first; angles near the wrap point would read 360 deg off.")
                return 1
            if not have_cal:
                print(f"No {a.out} yet: run without --check first.")
                return 1
            live_check(bus, cfg)
            return 0
        show = None if a.no_pictures else sim_pictures(cfg)
        cal = Calibrator(bus, cfg, terminal_wait, show=show)
        if a.only and not a.out.exists():
            print(f"No {a.out} yet: calibrate all joints first (without --only).")
            return 1
        results = cal.run(a.only)
        if not results:
            return 1
        path = save_one(results[0], cal, a.out) if a.only else save(results, cal, a.out, port)
        if any(WRAP_NOTE in n for r in results for n in r.notes):
            print("Its range crosses the servo's wrap point: run --fix-wrap next (it only touches that joint).")
        flagged = [r.name for r in results if r.notes]
        print(f"\nSaved {path}." + (f" Check the notes for: {', '.join(flagged)} (re-run to redo)." if flagged
                                     else " Verify with --check: the numbers should match the sim's pose."))
        return 0
    finally:
        try:
            bus.set_torque([j.id for j in cfg.joints], False)
        except ServoBusError as e:   # don't hide the real error; torque was already off for these tools
            print(f"(couldn't confirm torque off at exit: {e})")
        finally:
            bus.close()


if __name__ == "__main__":
    sys.exit(main())
