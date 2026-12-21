"""Check the gripper ToF (VL53L1X) on the Pi.

    python -m jarvis_arm.tools.tof_test                    # live readings, Ctrl-C to stop
    python -m jarvis_arm.tools.tof_test --target-mm 100    # accuracy + the offset to put in config

For --target-mm: hold a flat, matte, light card square-on to the sensor, that
far from the sensor's front face (measure it), and keep it still for a few
seconds. Do it at 50 and 150 mm too: the offset should be about the same.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

from ..config import load_config
from ..drivers.tof import VL53L1XToF


def summarise(readings: list[int | None], target_mm: float | None = None) -> str:
    good = [r for r in readings if r is not None]
    if not good:
        return f"0/{len(readings)} valid readings: nothing in range (or the beam misses the card)"
    out = (f"{len(good)}/{len(readings)} valid, mean {statistics.fmean(good):.1f} mm, "
           f"spread (std) {statistics.pstdev(good):.1f} mm, min {min(good)} max {max(good)}")
    if target_mm is not None:
        off = target_mm - statistics.fmean(good)
        out += f"\noffset: {off:+.0f} mm -> put  tof: {{offset_mm: {round(off)}}}  in config.yaml "
        out += "(ADD it to any offset already there)"
        if len(good) < 0.9 * len(readings):
            out += "\n  many invalid readings: card too small/far for the beam, or too shiny"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the gripper ToF sensor.")
    ap.add_argument("--target-mm", type=float, help="known distance to a flat card: measure accuracy/offset")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--roi", type=int, help="override config tof.roi (4..16)")
    a = ap.parse_args(argv)
    t = load_config().tof
    tof = VL53L1XToF(t.i2c_bus, t.address, a.roi or t.roi, t.timing_budget_ms, t.offset_mm)
    try:
        tof.start()
    except RuntimeError as e:
        print(e)
        return 1
    try:
        if a.target_mm is not None:
            print(f"Hold the card {a.target_mm:.0f} mm away for {a.seconds:.0f} s...")
            end, readings = time.monotonic() + a.seconds, []
            while time.monotonic() < end:
                readings.append(tof.read_mm())
            print(summarise(readings, a.target_mm))
            return 0
        print("Live (mm). Ctrl-C to stop.")
        n, t0 = 0, time.monotonic()
        while True:
            mm = tof.read_mm()
            n += 1
            rate = n / max(time.monotonic() - t0, 1e-6)
            print(f"\r  {'  --  ' if mm is None else f'{mm:5d} '} mm   ({rate:4.1f} Hz)   ", end="", flush=True)
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        tof.stop()


if __name__ == "__main__":
    sys.exit(main())
