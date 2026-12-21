"""Wrist-camera calibration: the maths (the terminal tool is tools/camera_calib.py).

Two things must be known before a pixel can be turned into a table position:

1. INTRINSICS - the lens: focal lengths, image centre, distortion. From ~20
   photos of a printed checkerboard held at different places and angles
   (OpenCV's calibrateCamera).

2. WHERE THE CAMERA SITS ON THE GRIPPER (hand-eye) - the 3D-printed mount puts
   it roughly at kinematics.CAMERA_IN_GRIPPER, but a few mm / degrees off there
   is a cm off on the table. Lay the board flat on the table, look at it from
   ~10 arm poses: each photo gives the board's pose seen from the camera, the
   joint angles give the gripper's pose from FK. The board doesn't move, so
   only one camera-in-gripper transform makes all the views agree.

Everything is saved to calib/camera.yaml and loaded by the app on the real arm.
Frames: OpenCV camera axes (+x right, +y down, +z forward), metres, base frame
as in arm/kinematics.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from ..arm.kinematics import CAMERA_IN_GRIPPER, _MJ_TO_CV, fk_frames, transform
from .calibration import Intrinsics

CALIB_PATH = Path(__file__).resolve().parents[2] / "calib" / "camera.yaml"

# Default board: 9x6 inner corners (10x7 squares), 25 mm squares: fits A4 / Letter.
PATTERN = (9, 6)
SQUARE_M = 0.025

NOMINAL_T_GRIPPER_CAM = transform(_MJ_TO_CV, CAMERA_IN_GRIPPER)


# ------------------------------------------------------------------ data
@dataclass
class CameraCalib:
    intr: Intrinsics
    width: int
    height: int
    rms_px: float = 0.0                       # intrinsics reprojection error
    T_gripper_cam: np.ndarray | None = None   # 4x4; None = not hand-eye calibrated yet
    hand_eye_px: float | None = None          # hand-eye reprojection error (all views)
    notes: dict = field(default_factory=dict)

    def scaled(self, width: int, height: int) -> Intrinsics:
        """Intrinsics for another resolution of the same sensor mode (same aspect)."""
        if (width, height) == (self.width, self.height):
            return self.intr
        sx, sy = width / self.width, height / self.height
        i = self.intr
        return Intrinsics(i.fx * sx, i.fy * sy, i.cx * sx, i.cy * sy, i.dist)

    def T(self) -> np.ndarray:
        return NOMINAL_T_GRIPPER_CAM if self.T_gripper_cam is None else self.T_gripper_cam


def save(cal: CameraCalib, path: Path = CALIB_PATH) -> Path:
    i = cal.intr
    data = {"calibrated": date.today().isoformat(), "width": cal.width, "height": cal.height,
            "fx": float(i.fx), "fy": float(i.fy), "cx": float(i.cx), "cy": float(i.cy),
            "dist": [float(d) for d in i.dist], "rms_px": round(float(cal.rms_px), 3)}
    if cal.T_gripper_cam is not None:
        data["T_gripper_cam"] = [[round(float(v), 6) for v in row] for row in cal.T_gripper_cam]
        data["hand_eye_px"] = round(float(cal.hand_eye_px or 0), 3)
    if cal.notes:
        data["notes"] = cal.notes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Written by jarvis_arm.tools.camera_calib: wrist camera intrinsics and its\n"
                    "# pose in the gripper frame (OpenCV axes, metres).\n" + yaml.safe_dump(data, sort_keys=False))
    return path


def load(path: Path = CALIB_PATH) -> CameraCalib | None:
    if not path.exists():
        return None
    d = yaml.safe_load(path.read_text())
    T = np.array(d["T_gripper_cam"], float) if "T_gripper_cam" in d else None
    return CameraCalib(Intrinsics(d["fx"], d["fy"], d["cx"], d["cy"], tuple(d.get("dist", ()))),
                       int(d["width"]), int(d["height"]), d.get("rms_px", 0.0), T, d.get("hand_eye_px"),
                       d.get("notes", {}))


# ------------------------------------------------------------------ board
def board_points(pattern: tuple[int, int] = PATTERN, square_m: float = SQUARE_M) -> np.ndarray:
    """Inner-corner positions on the board (z = 0), in the order OpenCV finds them."""
    cols, rows = pattern
    g = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return np.hstack([g, np.zeros((len(g), 1))]).astype(np.float32)


def board_image(pattern: tuple[int, int] = PATTERN, square_mm: float = SQUARE_M * 1000,
                dpi: int = 300, margin_mm: float = 8) -> np.ndarray:
    """A printable checkerboard (grayscale), exactly square_mm per square when
    printed at `dpi` with no scaling."""
    px = dpi / 25.4
    sq = square_mm * px
    cols, rows = pattern[0] + 1, pattern[1] + 1
    m = int(round(margin_mm * px))
    w, h = int(round(cols * sq)) + 2 * m, int(round(rows * sq)) + 2 * m
    img = np.full((h, w), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0, y0 = m + int(round(c * sq)), m + int(round(r * sq))
                img[y0:m + int(round((r + 1) * sq)), x0:m + int(round((c + 1) * sq))] = 0
    return img


def find_corners(image: np.ndarray, pattern: tuple[int, int] = PATTERN) -> np.ndarray | None:
    """Sub-pixel inner corners (N, 2) or None. Works on BGR or gray images."""
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
                                              | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = corners.reshape(-1, 2).astype(np.float32)
    # OpenCV may return the corners starting from either end (the board turned
    # 180 deg). Fine for the lens, fatal for hand-eye, which needs the SAME board
    # origin in every view. The board is 10x7 squares, so it isn't symmetric:
    # the square just outside corner 0 is black on the printout (board_image) and
    # the one just outside the LAST corner is white.
    cols, rows = pattern
    if (_square_brightness(gray, c, pattern, -0.5, -0.5)
            > _square_brightness(gray, c, pattern, cols - 0.5, rows - 0.5)):
        c = c[::-1].copy()
    return c


def _square_brightness(gray: np.ndarray, c: np.ndarray, pattern, bx: float, by: float) -> float:
    """Mean brightness around board position (bx, by) in squares from corner 0."""
    import cv2
    H, _ = cv2.findHomography(board_points(pattern, 1.0)[:, :2], c)
    u, v = cv2.perspectiveTransform(np.array([[[bx, by]]], np.float64), H).ravel()
    r = 2
    y0, x0 = int(round(v)), int(round(u))
    patch = gray[max(y0 - r, 0):y0 + r + 1, max(x0 - r, 0):x0 + r + 1]
    return float(patch.mean()) if patch.size else 128.0


# ------------------------------------------------------------------ intrinsics
def calibrate_intrinsics(views: list[np.ndarray], size: tuple[int, int], pattern=PATTERN,
                         square_m: float = SQUARE_M) -> tuple[CameraCalib, list[float]]:
    """views: corner arrays from find_corners. Returns the calibration and each
    view's RMS error (a bad view - blurred, misdetected - stands out there)."""
    import cv2
    if len(views) < 5:
        raise ValueError(f"need at least 5 board views, have {len(views)}")
    obj = [board_points(pattern, square_m)] * len(views)
    img = [v.reshape(-1, 1, 2) for v in views]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
    per_view = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))
    intr = Intrinsics(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]),
                      tuple(float(d) for d in dist.ravel()))
    return CameraCalib(intr, size[0], size[1], float(rms)), per_view


def coverage(views: list[np.ndarray], size: tuple[int, int], cells: int = 3) -> np.ndarray:
    """How many views put board corners in each cell of a cells x cells grid of
    the image. Distortion lives at the edges: every cell should be covered."""
    grid = np.zeros((cells, cells), int)
    for v in views:
        hit = np.zeros_like(grid, bool)
        cx = np.clip((v[:, 0] / size[0] * cells).astype(int), 0, cells - 1)
        cy = np.clip((v[:, 1] / size[1] * cells).astype(int), 0, cells - 1)
        hit[cy, cx] = True
        grid += hit
    return grid


# ------------------------------------------------------------------ hand-eye
def board_pose(corners: np.ndarray, intr: Intrinsics, pattern=PATTERN, square_m: float = SQUARE_M) -> np.ndarray:
    """4x4 pose of the board in the camera frame (solvePnP)."""
    import cv2
    ok, r, t = cv2.solvePnP(board_points(pattern, square_m), corners.reshape(-1, 1, 2), intr.K,
                            np.array(intr.dist, float), flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("solvePnP failed")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    return T


def gripper_pose(q_deg: Sequence[float]) -> np.ndarray:
    return fk_frames(q_deg)["wrist_roll"]


def _project(T_cam_board: np.ndarray, intr: Intrinsics, pts: np.ndarray) -> np.ndarray:
    import cv2
    r = cv2.Rodrigues(T_cam_board[:3, :3])[0]
    proj, _ = cv2.projectPoints(pts, r, T_cam_board[:3, 3], intr.K, np.array(intr.dist, float))
    return proj.reshape(-1, 2)


def _pose_vec(T: np.ndarray) -> np.ndarray:
    import cv2
    return np.concatenate([cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])


def _vec_pose(v: np.ndarray) -> np.ndarray:
    import cv2
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(v[:3])[0], v[3:]
    return T


def _residuals(X: np.ndarray, B: np.ndarray, views, intr, pts) -> np.ndarray:
    """Pixel errors of every corner in every view, predicted from camera-in-gripper
    X and board-in-base B."""
    out = []
    for q, corners in views:
        T_cam_board = np.linalg.inv(gripper_pose(q) @ X) @ B
        out.append((_project(T_cam_board, intr, pts) - corners).ravel())
    return np.concatenate(out)


@dataclass
class HandEye:
    T_gripper_cam: np.ndarray
    T_base_board: np.ndarray
    rms_px: float
    per_view_px: list[float]
    board_spread_mm: float          # how far apart the views put the board (before refining)


def calibrate_hand_eye(views: list[tuple[Sequence[float], np.ndarray]], intr: Intrinsics, pattern=PATTERN,
                       square_m: float = SQUARE_M, iters: int = 30) -> HandEye:
    """views: (5 arm joint angles in degrees, board corners) with the board lying
    still on the table. Closed-form start (OpenCV calibrateHandEye, the method
    that agrees best), then refined on the pixel errors of all views at once."""
    import cv2
    if len(views) < 6:
        raise ValueError(f"need at least 6 arm poses, have {len(views)}")
    pts = board_points(pattern, square_m)
    G = [gripper_pose(q) for q, _ in views]
    C = [board_pose(c, intr, pattern, square_m) for _, c in views]
    best = None
    for method in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_DANIILIDIS):
        R, t = cv2.calibrateHandEye([g[:3, :3] for g in G], [g[:3, 3] for g in G],
                                    [c[:3, :3] for c in C], [c[:3, 3] for c in C], method=method)
        X = transform(R, t.ravel())
        boards = [g @ X @ c for g, c in zip(G, C)]
        spread = max(np.linalg.norm(b[:3, 3] - boards[0][:3, 3]) for b in boards)
        if best is None or spread < best[1]:
            best = (X, spread, boards)
    X, spread, boards = best
    B = boards[0].copy()
    # average board pose as the start (rotation: re-orthonormalised mean)
    B[:3, 3] = np.mean([b[:3, 3] for b in boards], axis=0)
    U, _, Vt = np.linalg.svd(np.sum([b[:3, :3] for b in boards], axis=0))
    B[:3, :3] = U @ Vt

    # Levenberg-Marquardt on (X, B): 12 parameters, numeric Jacobian
    p = np.concatenate([_pose_vec(X), _pose_vec(B)])
    f = lambda p: _residuals(_vec_pose(p[:6]), _vec_pose(p[6:]), views, intr, pts)  # noqa: E731
    r = f(p)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for k in range(len(p)):
            d = np.zeros_like(p)
            d[k] = 1e-6
            J[:, k] = (f(p + d) - r) / 1e-6
        H, g = J.T @ J, J.T @ r
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)), -g)
        r_new = f(p + step)
        if r_new @ r_new < r @ r:
            p, r, lam = p + step, r_new, lam / 3
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 5
    X, B = _vec_pose(p[:6]), _vec_pose(p[6:])
    per_view = [float(np.sqrt(np.mean(r[i * 2 * len(pts):(i + 1) * 2 * len(pts)] ** 2)))
                for i in range(len(views))]
    return HandEye(X, B, float(np.sqrt(np.mean(r ** 2)) * math.sqrt(2)), per_view, spread * 1000)


def compare_to_nominal(T: np.ndarray) -> tuple[float, float]:
    """(mm, deg) between a calibrated camera pose and the CAD one."""
    d_mm = float(np.linalg.norm(T[:3, 3] - NOMINAL_T_GRIPPER_CAM[:3, 3]) * 1000)
    R = NOMINAL_T_GRIPPER_CAM[:3, :3].T @ T[:3, :3]
    d_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    return d_mm, d_deg


# ------------------------------------------------------------------ the real arm's projection
def make_pixel_to_table(cal: CameraCalib, joint_deg, table_z: float, width: int, height: int):
    """pixel_to_table(u, v, z=None) for the real arm: undistort the pixel, cast
    its ray from the camera pose at the CURRENT joint angles (joint_deg() -> 5
    arm angles), intersect with the plane at height z (default: the table)."""
    import cv2
    from .calibration import pixel_to_table
    intr = cal.scaled(width, height)
    K, dist = intr.K, np.array(intr.dist, float)
    pinhole = Intrinsics(intr.fx, intr.fy, intr.cx, intr.cy)
    X = cal.T()

    def p2t(u: float, v: float, z: float | None = None):
        und = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist, P=K).ravel()
        T_base_cam = gripper_pose(joint_deg()) @ X
        return pixel_to_table(float(und[0]), float(und[1]), pinhole, T_base_cam, table_z if z is None else z)
    return p2t
