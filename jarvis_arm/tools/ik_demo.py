"""See inverse kinematics work in the simulator.

    python -m jarvis_arm.tools.ik_demo                       # hover over every sim object
    python -m jarvis_arm.tools.ik_demo --xyz 0.25,0.05,0.04  # one target (m), steepest pitch
    python -m jarvis_arm.tools.ik_demo --xyz 0.30,0,0.10 --pitch -45
    python -m jarvis_arm.tools.ik_demo --snapshot logs/ik    # also save an image per target
    mjpython -m jarvis_arm.tools.ik_demo --viewer            # watch it (macOS needs mjpython)

For each target: IK -> joint angles -> the real ArmController moves the simulated
servos -> we compare where MuJoCo says the tip ended up against the target.
The gap is what IK can't see: servo tracking error, gravity sag, timing.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xyz", help="target tip position x,y,z in metres (default: above each sim object)")
    ap.add_argument("--pitch", type=float, default=None,
                    help="approach pitch in degrees (-90 = straight down); default: steepest reachable")
    ap.add_argument("--hover", type=float, default=0.05, help="height above each object's top (m)")
    ap.add_argument("--snapshot", metavar="DIR")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args(argv)

    import numpy as np

    from ..arm.controller import ArmController
    from ..arm.kinematics import ARM_JOINTS
    from ..config import load_config
    from ..drivers.sim import OVERVIEW_CAM, SimServoBus, SimWorld, render_once

    cfg = load_config(a.config)
    cfg.mode = "sim"
    if a.xyz:
        x, y, z = (float(v) for v in a.xyz.split(","))
        targets = [("target", x, y, z)]
    else:
        targets = [(o.label, o.pos[0], o.pos[1], cfg.workspace.table_z_m + 2 * o.half_height + a.hover)
                   for o in cfg.sim.objects]

    world = SimWorld(cfg)
    bus = SimServoBus(world, cfg)
    if a.viewer:
        world.launch_viewer()
    world.start()
    ctl = ArmController(bus, cfg)
    ctl.start()
    out = Path(a.snapshot) if a.snapshot else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    try:
        for label, x, y, z in targets:
            want = "steepest reachable" if a.pitch is None else f"{a.pitch:.0f} deg"
            print(f"\n== {label}: tip -> ({x:.3f}, {y:.3f}, {z:.3f}) m, pitch {want}")
            t0 = time.monotonic()
            r = ctl.move_tool(x, y, z, a.pitch)
            if not r.ok:
                print(f"   refused/failed: {r.reason}")
                continue
            time.sleep(0.3)                                   # let it settle
            q = ctl.joint_positions()
            print("   joints: " + ", ".join(f"{n}={q[n]:.1f}" for n in ARM_JOINTS))
            fk_p, _ = ctl.tool_pose()                         # where FK thinks the tip is (from encoder angles)
            with world.lock:
                true_p = world.data.site("gripperframe").xpos.copy()
                approach = -world.data.body("gripper").xmat.reshape(3, 3)[:, 2]
            err = np.linalg.norm(true_p - [x, y, z]) * 1000
            pitch = math.degrees(math.asin(max(-1, min(1, approach[2]))))
            print(f"   reached in {time.monotonic() - t0:.1f}s; physical tip error {err:.1f} mm, "
                  f"pitch {pitch:.1f} deg; FK-from-encoders vs truth "
                  f"{np.linalg.norm(np.array(fk_p) - true_p) * 1000:.2f} mm")
            if out:
                f = out / f"{label.replace(' ', '_')}.png"
                import cv2
                cv2.imwrite(str(f), render_once(world, OVERVIEW_CAM, 800, 600))
                print(f"   snapshot -> {f}")
        ctl.move_to_named("home")
        if a.viewer:
            print("\nClose the viewer window to exit.")
            while world._viewer is not None and world._viewer.is_running():
                time.sleep(0.2)
    finally:
        ctl.shutdown()
        world.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
