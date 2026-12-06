"""Check the Python servo driver (drivers/servo_bus.FeetechServoBus) on the real servos.

`tools/servo_setup.cpp` proved the wiring, IDs and power. This proves the code the
app actually uses: the scservo_sdk-based driver, including SYNC WRITE (one packet
moves several servos at once), which servo_setup never sends.

    pip install -e '.[hw]'                                   # once: pyserial + feetech-servo-sdk
    python -m jarvis_arm.tools.bus_check --port /dev/cu.usbmodemXXXX
    python -m jarvis_arm.tools.bus_check --port ... --no-move        # read-only checks
    python -m jarvis_arm.tools.bus_check --port ... --ids 1 6        # only some servos

Steps: ping -> telemetry -> read speed -> each servo alone +-13 deg -> all together
+-9 deg (sync write) -> torque off. Every move starts from where the servo already
is, so it's safe on loose servos AND an assembled arm (hold the arm up: it drops
when torque goes off). Stops and goes limp if a servo pushes hard (load > 50 %),
doesn't arrive, or on Ctrl-C. Writes RAM registers only (torque, goal).
"""
from __future__ import annotations

import argparse
import sys
import time

from ..config import load_config
from ..drivers.servo_bus import FeetechServoBus, ServoBus, ServoBusError, TICK_MAX

SPEED = 400              # ticks/s, about 35 deg/s
SOLO_TICKS = 150         # about 13 deg
SYNC_TICKS = 100         # about 9 deg
LOAD_LIMIT_PCT = 50.0
ARRIVE_TICKS = 10
MOVE_TIMEOUT_S = 4.0


class CheckFailed(RuntimeError):
    pass


def offset_goal(start: int, delta: int) -> int:
    """start+delta, mirrored to start-delta if that would leave 0..4095 (no wrap-around)."""
    g = start + delta
    return g if 0 <= g <= TICK_MAX else start - delta


def move_and_wait(bus: ServoBus, goals: dict[int, int], log=print) -> None:
    """Send goals in ONE sync write, wait until every servo is within ARRIVE_TICKS."""
    bus.sync_write_goals(goals, SPEED)
    deadline = time.monotonic() + MOVE_TIMEOUT_S
    over: dict[int, int] = {i: 0 for i in goals}
    while True:
        time.sleep(0.03)
        tel = bus.read_telemetry(goals)
        for i, t in tel.items():
            over[i] = over[i] + 1 if abs(t.load_pct) > LOAD_LIMIT_PCT else 0
            if over[i] >= 3:
                raise CheckFailed(f"[{i}] load {t.load_pct:+.0f}% at {t.position}: pushing on something")
        if all(abs(tel[i].position - g) <= ARRIVE_TICKS for i, g in goals.items()):
            log("    " + "  ".join(f"[{i}] {tel[i].position:4d}/{g:4d} {tel[i].load_pct:+5.1f}%"
                                  for i, g in goals.items()))
            return
        if time.monotonic() > deadline:
            stuck = {i: tel[i].position for i, g in goals.items() if abs(tel[i].position - g) > ARRIVE_TICKS}
            raise CheckFailed(f"didn't arrive in {MOVE_TIMEOUT_S:.0f} s: {stuck} (goals {goals})")


def hold_here(bus: ServoBus, ids: list[int]) -> dict[int, int]:
    """Torque on without a jump: the goal is set to where each servo already is first."""
    start = bus.read_positions(ids)
    bus.sync_write_goals(start, SPEED)
    bus.set_torque(ids, True)
    return start


def run_checks(bus: ServoBus, ids: list[int], move: bool = True, log=print) -> list[str]:
    """Returns the list of problems (empty = all good). Leaves every servo limp."""
    problems: list[str] = []

    log("1. ping")
    missing = [i for i in ids if not bus.ping(i)]
    if missing:
        return [f"no answer from {missing}: check the chain cable into those servos"]
    log(f"    all {len(ids)} answer")

    log("2. telemetry")
    tel = bus.read_telemetry(ids)
    for i in ids:
        t = tel[i]
        log(f"    [{i}] pos {t.position:4d}  load {t.load_pct:+5.1f}%  {t.voltage_v:4.1f} V  {t.temp_c:.0f} C")
        if not 11.0 <= t.voltage_v <= 13.0:
            problems.append(f"[{i}] {t.voltage_v:.1f} V (want ~12 V): supply or cable")
        if t.temp_c > 50:
            problems.append(f"[{i}] {t.temp_c:.0f} C at rest: too hot")

    log("3. read speed")
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        bus.read_positions(ids)
    ms = 1000 * (time.perf_counter() - t0) / n
    log(f"    read_positions({len(ids)} servos): {ms:.1f} ms  (~{1000 / max(ms, 0.1):.0f} Hz)")
    if ms > 20:
        problems.append(f"reading {len(ids)} servos takes {ms:.0f} ms: "
                        "tell me: the controller loop wants < 20 ms")

    if not move:
        return problems

    try:
        log(f"4. each servo alone, +-{SOLO_TICKS * 360 / 4096:.0f} deg")
        for i in ids:
            start = hold_here(bus, [i])[i]
            for g in (offset_goal(start, SOLO_TICKS), offset_goal(start, -SOLO_TICKS), start):
                move_and_wait(bus, {i: g}, log)
            bus.set_torque([i], False)

        log(f"5. all together (one sync write), +-{SYNC_TICKS * 360 / 4096:.0f} deg")
        start = hold_here(bus, ids)
        for d in (SYNC_TICKS, -SYNC_TICKS, 0):
            move_and_wait(bus, {i: offset_goal(p, d) if d else p for i, p in start.items()}, log)
    except CheckFailed as e:
        problems.append(str(e))
    finally:
        bus.set_torque(ids, False)
        log("    torque off")
    return problems


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Check the Python servo driver on the real bus.")
    ap.add_argument("--port", default=cfg.servo_bus.port, help=f"default from config: {cfg.servo_bus.port}")
    ap.add_argument("--ids", type=int, nargs="+", default=[j.id for j in cfg.joints])
    ap.add_argument("--no-move", action="store_true", help="only ping/read, torque stays off")
    a = ap.parse_args(argv)

    bus = FeetechServoBus(a.port)
    try:
        bus.open()
    except ServoBusError as e:
        print(f"can't open the bus: {e}")
        return 1
    try:
        problems = run_checks(bus, a.ids, move=not a.no_move)
    except KeyboardInterrupt:
        print("\nstopped")
        problems = ["stopped by Ctrl-C"]
    except ServoBusError as e:
        problems = [f"bus error: {e}"]
    finally:
        try:
            bus.set_torque(a.ids, False)
        except ServoBusError:
            pass
        bus.close()

    if problems:
        print("\nPROBLEMS:\n" + "\n".join(f"  - {p}" for p in problems))
        return 1
    print("\nAll good: FeetechServoBus works on this bus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
