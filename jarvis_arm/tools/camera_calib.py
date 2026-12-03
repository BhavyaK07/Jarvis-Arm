"""Calibrate the wrist camera. Three steps, each its own command:

  1. board       write a checkerboard to print (logs/calib/board.pdf + .png)
                 Print at 100% / "actual size", tape it FLAT to something stiff,
                 measure one square with calipers, pass it as --square-mm.
  2. intrinsics  the lens. Camera on USB (or the Pi), arm not needed. Hold the
                 board in front of the camera: near, far, tilted, in every part
                 of the picture. It captures a view whenever the board is still
                 and somewhere new, until it has enough.
  3. handeye     where the camera sits on the gripper. Needs the assembled arm
                 and calib/joints.yaml (joint_calib). Board flat on the table, it
                 must NOT move; torque is off: move the arm by hand so the camera
                 sees the board from ~12 different poses (high, low, tilted, wrist
                 rolled).
  4. check       live: where the board's corner is on the table, from the arm's
                 current pose. Move the arm around - the numbers should stay put
                 (a few mm). Measure it with a ruler from the base centre too.

    .venv/bin/python -m jarvis_arm.tools.camera_calib board
    .venv/bin/python -m jarvis_arm.tools.camera_calib intrinsics --square-mm 24.9
    .venv/bin/python -m jarvis_arm.tools.camera_calib handeye --square-mm 24.9 --port /dev/cu.usbmodemXXXX
    .venv/bin/python -m jarvis_arm.tools.camera_calib check --square-mm 24.9 --port ...

Everything is written to calib/camera.yaml (steps 2 and 3 update it). The app
uses it on the real arm; until it exists the robot refuses to scan.
No windows: progress is printed, and logs/calib/view.jpg always holds the
latest frame with what was detected drawn on it (open it to see what the
camera sees).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from ..config import load_config
from ..perception import camera_calib as cc

OUT = Path("logs/calib")
INTRINSIC_VIEWS = 20
HANDEYE_VIEWS = 12
STILL_PX = 1.5          # corners moved less than this between frames = board held still
NEW_VIEW_SHIFT = 0.08   # centre moved this fraction of the image width...
NEW_VIEW_SCALE = 0.15   # ...or size changed this much...
NEW_VIEW_TILT = 0.12    # ...or perspective (side-length ratio) changed this much
NEW_POSE_DEG = 10.0     # hand-eye: gripper turned at least this much...
NEW_POSE_M = 0.03       # ...or moved this far, from every pose already captured
STILL_DEG = 0.3         # joints moved less than this between reads = arm held still


# ------------------------------------------------------------------ helpers
def _cv2():
    import cv2
    return cv2


def _write_view(img: np.ndarray, corners: np.ndarray | None, pattern, text: str) -> None:
    cv2 = _cv2()
    out = img.copy()
    if corners is not None:
        cv2.drawChessboardCorners(out, pattern, corners.reshape(-1, 1, 2), True)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "view.jpg"), out)


def _shape(c: np.ndarray, pattern) -> np.ndarray:
    """centre x, centre y, size, and two side-length ratios (perspective)."""
    cols, rows = pattern
    g = c.reshape(rows, cols, 2)
    top, bot = np.linalg.norm(g[0, -1] - g[0, 0]), np.linalg.norm(g[-1, -1] - g[-1, 0])
    left, right = np.linalg.norm(g[-1, 0] - g[0, 0]), np.linalg.norm(g[-1, -1] - g[0, -1])
    return np.array([*c.mean(0), math.sqrt(max(top * left, 1e-9)), top / max(bot, 1e-9), left / max(right, 1e-9)])


def is_new_view(c: np.ndarray, taken: list[np.ndarray], width: int, pattern) -> bool:
    s = _shape(c, pattern)
    for t in taken:
        u = _shape(t, pattern)
        if (np.hypot(*(s[:2] - u[:2])) < NEW_VIEW_SHIFT * width and abs(s[2] / u[2] - 1) < NEW_VIEW_SCALE
                and abs(s[3] - u[3]) < NEW_VIEW_TILT and abs(s[4] - u[4]) < NEW_VIEW_TILT):
            return False
    return True


def is_new_pose(G: np.ndarray, taken: list[np.ndarray]) -> bool:
    for T in taken:
        R = T[:3, :3].T @ G[:3, :3]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
        if ang < NEW_POSE_DEG and np.linalg.norm(T[:3, 3] - G[:3, 3]) < NEW_POSE_M:
            return False
    return True


def _grid(cov: np.ndarray) -> str:
    return " / ".join(" ".join(f"{n:2d}" for n in row) for row in cov)


def _camera(cfg, index: int | None):
    from ..drivers.camera import open_camera
    if index is not None:
        cfg.camera.driver, cfg.camera.index = "opencv", index
    cam = open_camera(cfg)
    cam.start()
    t0 = time.monotonic()
    while cam.latest() is None:
        if time.monotonic() - t0 > 5:
            cam.stop()
            raise SystemExit("no frames from the camera (wrong --camera index? on the Pi: camera.driver)")
        time.sleep(0.05)
    return cam


def _frames(cam):
    """Yield each new frame."""
    last = None
    while True:
        f = cam.latest()
        if f is not None and f is not last:
            last = f
            yield f.image
        else:
            time.sleep(0.01)


# ------------------------------------------------------------------ 1. board
def cmd_board(a) -> int:
    from PIL import Image
    img = cc.board_image(a.pattern, a.square_mm, dpi=300)
    OUT.mkdir(parents=True, exist_ok=True)
    pil = Image.fromarray(img)
    pil.save(OUT / "board.png", dpi=(300, 300))
    pil.convert("RGB").save(OUT / "board.pdf", resolution=300)
    w_mm, h_mm = img.shape[1] / 300 * 25.4, img.shape[0] / 300 * 25.4
    print(f"Wrote {OUT / 'board.pdf'} ({w_mm:.0f} x {h_mm:.0f} mm, {a.pattern[0]}x{a.pattern[1]} inner "
          f"corners, {a.square_mm} mm squares).\nPrint at 100% / actual size (NOT 'fit to page'), glue or tape "
          f"it perfectly flat to cardboard/foam board, then measure a row of 9 squares with calipers and divide "
          f"by 9: that's your --square-mm.")
    return 0


# ------------------------------------------------------------------ 2. intrinsics
def collect_intrinsic_views(frames, pattern, want: int = INTRINSIC_VIEWS, say=print,
                            show=_write_view) -> tuple[list[np.ndarray], tuple[int, int]]:
    views: list[np.ndarray] = []
    prev = None
    size = None
    last_msg = 0.0
    for img in frames:
        size = (img.shape[1], img.shape[0])
        c = cc.find_corners(img, pattern)
        still = c is not None and prev is not None and float(np.abs(c - prev).max()) < STILL_PX
        prev = c
        cov = cc.coverage(views, size)
        if still and is_new_view(c, views, size[0], pattern):
            views.append(c)
            cov = cc.coverage(views, size)
            say(f"  captured {len(views)}/{want}   coverage (views per image area): {_grid(cov)}")
        elif time.monotonic() - last_msg > 2:
            last_msg = time.monotonic()
            say("  board not seen" if c is None else
                "  hold still..." if not still else "  seen - move it somewhere new (edges/corners, tilt it)")
        show(img, c, pattern, f"{len(views)}/{want}")
        if len(views) >= want and cov.min() >= 2:
            break
    return views, size


def calibrate_views(views, size, pattern, square_m, say=print) -> cc.CameraCalib:
    cal, per_view = cc.calibrate_intrinsics(views, size, pattern, square_m)
    med = float(np.median(per_view))
    keep = [v for v, e in zip(views, per_view) if e <= max(3 * med, 0.5)]
    if len(keep) < len(views) and len(keep) >= 8:
        say(f"  dropped {len(views) - len(keep)} blurry/odd view(s), recalibrating")
        cal, per_view = cc.calibrate_intrinsics(keep, size, pattern, square_m)
    return cal


def cmd_intrinsics(a) -> int:
    cfg = load_config()
    cam = _camera(cfg, a.camera)
    print(f"Hold the board in front of the camera. Need {INTRINSIC_VIEWS} views covering the whole picture "
          f"(near, far, tilted ~30 deg, in the corners). Live view: {OUT / 'view.jpg'}")
    try:
        views, size = collect_intrinsic_views(_frames(cam), a.pattern)
    except KeyboardInterrupt:
        print("stopped")
        return 1
    finally:
        cam.stop()
    cal = calibrate_views(views, size, a.pattern, a.square_mm / 1000)
    old = cc.load(a.out)
    if old is not None and old.T_gripper_cam is not None:
        print("  note: the old hand-eye result was made with the old intrinsics: run handeye again")
    cc.save(cal, a.out)
    i = cal.intr
    verdict = "good" if cal.rms_px < 0.5 else "ok" if cal.rms_px < 1.0 else "POOR - redo (blur? board not flat?)"
    print(f"\nSaved {a.out}: {size[0]}x{size[1]}, fx {i.fx:.0f} fy {i.fy:.0f}, centre ({i.cx:.0f}, {i.cy:.0f}), "
          f"error {cal.rms_px:.2f} px ({verdict}). Field of view "
          f"{math.degrees(2 * math.atan(size[0] / 2 / i.fx)):.0f} x {math.degrees(2 * math.atan(size[1] / 2 / i.fy)):.0f} deg.")
    return 0


# ------------------------------------------------------------------ 3. hand-eye
def _arm(cfg, port):
    from ..arm.kinematics import ARM_JOINTS, JointMap
    from ..drivers.servo_bus import FeetechServoBus
    from .joint_calib import CALIB_PATH, apply_calibration
    if not apply_calibration(cfg):
        raise SystemExit(f"Needs the joint calibration first ({CALIB_PATH}): python -m jarvis_arm.tools.joint_calib")
    bus = FeetechServoBus(port or cfg.servo_bus.port, cfg.servo_bus.baudrate)
    bus.open()
    jm = JointMap(cfg.joints)
    bus.set_torque(jm.ids, False)

    def q() -> list[float]:
        pos = bus.read_positions(jm.ids)
        return [jm.ticks_to_deg(n, pos[jm.by_name[n].id]) for n in ARM_JOINTS]
    return bus, jm, q


def collect_hand_eye_views(frames, read_q, pattern, want: int = HANDEYE_VIEWS, say=print, show=_write_view):
    views, poses = [], []
    prev_q = read_q()
    last_msg = 0.0
    for img in frames:
        q = read_q()
        still = max(abs(a - b) for a, b in zip(q, prev_q)) < STILL_DEG
        prev_q = q
        c = cc.find_corners(img, pattern)
        G = cc.gripper_pose(q)
        if c is not None and still and is_new_pose(G, poses):
            views.append((q, c))
            poses.append(G)
            say(f"  captured {len(views)}/{want}  (joints {', '.join(f'{v:.0f}' for v in q)})")
        elif time.monotonic() - last_msg > 2:
            last_msg = time.monotonic()
            say("  board not seen" if c is None else "  hold the arm still..." if not still
                else "  seen - move to a new pose (higher/lower, tilt the wrist, roll it)")
        show(img, c, pattern, f"{len(views)}/{want}")
        if len(views) >= want:
            break
    return views


def report_hand_eye(he: cc.HandEye, say=print) -> None:
    d_mm, d_deg = cc.compare_to_nominal(he.T_gripper_cam)
    p = he.T_base_board[:3, 3]
    verdict = "good" if he.rms_px < 1.5 else "ok" if he.rms_px < 3 else "POOR"
    say(f"\nCamera in gripper: {d_mm:.1f} mm and {d_deg:.1f} deg from the CAD position.")
    say(f"Fit error {he.rms_px:.2f} px ({verdict}); the views first disagreed by {he.board_spread_mm:.1f} mm.")
    worst = int(np.argmax(he.per_view_px))
    if he.per_view_px[worst] > 3 * float(np.median(he.per_view_px)) and he.per_view_px[worst] > 2:
        say(f"  view {worst + 1} fits badly ({he.per_view_px[worst]:.1f} px): was the arm or board moving?")
    if d_mm > 15 or d_deg > 10:
        say("  that's far from the CAD mount: check the board didn't move, and the joint calibration")
    say(f"Board's first corner (the red end of the pattern drawn in view.jpg): x {p[0] * 100:.1f} cm, y {p[1] * 100:.1f} cm "
        f"from the base centre, z {p[2] * 1000:.0f} mm. Measure it with a ruler: it should match to ~5 mm.")


def cmd_handeye(a) -> int:
    cfg = load_config()
    cal = cc.load(a.out)
    if cal is None:
        raise SystemExit("run `intrinsics` first")
    bus, jm, q = _arm(cfg, a.port)
    cam = _camera(cfg, a.camera)
    print(f"Board flat on the table where the camera can see it; DON'T move it from now on. Torque is off: "
          f"move the arm by hand to {HANDEYE_VIEWS} different poses looking at the board, holding each still "
          f"for a moment. Live view: {OUT / 'view.jpg'}")
    first = cam.latest().image
    frame_size = (first.shape[1], first.shape[0])
    try:
        views = collect_hand_eye_views(_frames(cam), q, a.pattern)
    except KeyboardInterrupt:
        print("stopped")
        return 1
    finally:
        cam.stop()
        bus.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "handeye_views.json").write_text(json.dumps([[list(v), c.tolist()] for v, c in views]))
    intr = cal.scaled(*frame_size)
    he = cc.calibrate_hand_eye(views, intr, a.pattern, a.square_mm / 1000)
    report_hand_eye(he)
    cal.T_gripper_cam, cal.hand_eye_px = he.T_gripper_cam, he.rms_px
    cc.save(cal, a.out)
    print(f"Saved {a.out}. Now run `check` and move the arm around.")
    return 0


# ------------------------------------------------------------------ 4. check
def cmd_check(a) -> int:
    cfg = load_config()
    cal = cc.load(a.out)
    if cal is None or cal.T_gripper_cam is None:
        raise SystemExit("run `intrinsics` and `handeye` first")
    bus, jm, q = _arm(cfg, a.port)
    cam = _camera(cfg, a.camera)
    seen: list[np.ndarray] = []
    print("Move the arm; the board corner's table position should stay put. Ctrl-C to stop.")
    try:
        for img in _frames(cam):
            c = cc.find_corners(img, a.pattern)
            if c is None:
                print("\r  board not seen                                  ", end="", flush=True)
                continue
            intr = cal.scaled(img.shape[1], img.shape[0])
            p = (cc.gripper_pose(q()) @ cal.T_gripper_cam @ cc.board_pose(c, intr, a.pattern, a.square_mm / 1000))[:3, 3]
            seen.append(p)
            spread = max(np.linalg.norm(s - seen[0]) for s in seen) * 1000
            print(f"\r  corner at x {p[0] * 100:6.1f} cm  y {p[1] * 100:6.1f} cm  z {p[2] * 1000:5.0f} mm"
                  f"   (moved {spread:4.1f} mm over {len(seen)} frames)", end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        cam.stop()
        bus.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate the wrist camera (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("board", "intrinsics", "handeye", "check"):
        p = sub.add_parser(name)
        p.add_argument("--square-mm", type=float, default=cc.SQUARE_M * 1000,
                       help="printed square size, MEASURED (default 25)")
        p.add_argument("--pattern", type=int, nargs=2, default=list(cc.PATTERN), metavar=("COLS", "ROWS"),
                       help="inner corners (default 9 6)")
        p.add_argument("--out", type=Path, default=cc.CALIB_PATH)
        if name != "board":
            p.add_argument("--camera", type=int, help="OpenCV camera index (default: config camera)")
        if name in ("handeye", "check"):
            p.add_argument("--port", help="servo adapter port (default: config servo_bus.port)")
    a = ap.parse_args(argv)
    a.pattern = tuple(a.pattern)
    return {"board": cmd_board, "intrinsics": cmd_intrinsics, "handeye": cmd_handeye, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
