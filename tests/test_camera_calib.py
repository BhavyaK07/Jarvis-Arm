"""Camera calibration on synthetic data: rendered checkerboard photos for the
lens, and FK + projected corners for where the camera sits on the gripper."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from jarvis_arm.arm.kinematics import transform  # noqa: E402
from jarvis_arm.perception import camera_calib as cc  # noqa: E402
from jarvis_arm.perception.calibration import Intrinsics  # noqa: E402
from jarvis_arm.tools import camera_calib as tool  # noqa: E402

SIZE = (640, 480)
TRUE = Intrinsics(560.0, 556.0, 322.0, 238.0)


def render_view(rvec, tvec, square_mm=25.0):
    """Photo of the printed board seen by a TRUE pinhole camera at (rvec, tvec)."""
    dpi = 100
    board = cc.board_image(cc.PATTERN, square_mm, dpi=dpi, margin_mm=15)
    px_per_m = dpi / 0.0254
    m, sq = 15e-3 * px_per_m, square_mm * 1e-3 * px_per_m
    # board-image pixel -> board metres (inner corner (0,0) at origin)
    A = np.array([[1 / px_per_m, 0, -(m + sq) / px_per_m], [0, 1 / px_per_m, -(m + sq) / px_per_m], [0, 0, 1]])
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    H = TRUE.K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec, float)]) @ A
    return cv2.warpPerspective(board, H, SIZE, borderValue=160)


@pytest.mark.parametrize("rvec,tvec", [((0.1, -0.2, 0.05), (-0.1, -0.06, 0.45)),
                                       ((0.1, 0.2, math.pi), (0.1, 0.06, 0.45)),        # board upside down
                                       ((-0.3, 0.1, math.pi / 2), (0.06, -0.1, 0.5))])
def test_corners_always_start_at_the_same_board_corner(rvec, tvec):
    """Hand-eye needs one board origin in every view, however the board is turned."""
    img = render_view(rvec, tvec)
    c = cc.find_corners(img)
    assert c is not None and c.shape == (54, 2)
    proj, _ = cv2.projectPoints(cc.board_points(), np.array(rvec), np.array(tvec), TRUE.K, np.zeros(5))
    assert np.abs(c - proj.reshape(-1, 2)).max() < 1.0                      # rendering blur


def test_intrinsics_from_photos():
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(26):
        r = rng.uniform(-0.45, 0.45, 3) * (1, 1, 0.5)
        t = (rng.uniform(-0.17, 0.0), rng.uniform(-0.12, 0.0), rng.uniform(0.35, 0.6))
        img = render_view(r, t)
        frames += [img, img]                       # shown twice = held still
    said = []
    views, size = tool.collect_intrinsic_views(iter(frames), cc.PATTERN, want=14, say=said.append,
                                               show=lambda *a: None)
    assert size == SIZE and len(views) >= 10
    cal = tool.calibrate_views(views, size, cc.PATTERN, cc.SQUARE_M, say=said.append)
    assert cal.rms_px < 0.5
    assert cal.intr.fx == pytest.approx(TRUE.fx, rel=0.01) and cal.intr.fy == pytest.approx(TRUE.fy, rel=0.01)
    assert cal.intr.cx == pytest.approx(TRUE.cx, abs=4) and cal.intr.cy == pytest.approx(TRUE.cy, abs=4)


def _hand_eye_views(X, B, intr, n=12, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    pts, views = cc.board_points(), []
    while len(views) < n:
        q = [rng.uniform(-30, 30), rng.uniform(-60, 10), rng.uniform(-20, 60), rng.uniform(40, 95), rng.uniform(-90, 90)]
        T = np.linalg.inv(cc.gripper_pose(q) @ X) @ B
        if T[2, 3] < 0.05:
            continue
        c = cc._project(T, intr, pts)
        if (c < 0).any() or (c[:, 0] > 1280).any() or (c[:, 1] > 720).any():
            continue
        views.append((q, (c + rng.normal(0, noise, c.shape)).astype(np.float32)))
    return views


def test_hand_eye_finds_a_mount_that_is_off():
    intr = Intrinsics(900, 905, 640, 360, (-0.25, 0.08, 0.001, -0.001, 0.0))
    X = cc.NOMINAL_T_GRIPPER_CAM @ transform(cv2.Rodrigues(np.radians([2, -1.5, 1.0]))[0], (0.003, -0.002, 0.002))
    B = transform(cv2.Rodrigues(np.array([0, 0, 0.3]))[0], (0.15, -0.06, 0.0))
    he = cc.calibrate_hand_eye(_hand_eye_views(X, B, intr), intr)
    assert np.linalg.norm(he.T_gripper_cam[:3, 3] - X[:3, 3]) < 0.0005          # < 0.5 mm
    R = X[:3, :3].T @ he.T_gripper_cam[:3, :3]
    assert math.degrees(math.acos(min(1.0, (np.trace(R) - 1) / 2))) < 0.2
    assert np.linalg.norm(he.T_base_board[:3, 3] - B[:3, 3]) < 0.001
    assert he.rms_px < 1.0
    mm, deg = cc.compare_to_nominal(he.T_gripper_cam)
    assert 3 < mm < 5 and 2 < deg < 3.5                                           # it noticed the mount is off


def test_pixel_to_table_on_the_real_arm_path(tmp_path):
    """Save -> load -> project: a board corner's pixel lands on its table position."""
    intr = Intrinsics(900, 905, 640, 360, (-0.25, 0.08, 0.001, -0.001, 0.0))
    X = cc.NOMINAL_T_GRIPPER_CAM @ transform(None, (0.002, 0.001, -0.003))
    cal = cc.CameraCalib(intr, 1280, 720, 0.3, X, 0.4)
    loaded = cc.load(cc.save(cal, tmp_path / "camera.yaml"))
    assert np.allclose(loaded.T_gripper_cam, X, atol=1e-6)
    q = [5.0, -20.0, 30.0, 70.0, 10.0]
    p2t = cc.make_pixel_to_table(loaded, lambda: q, table_z=0.0, width=640, height=360)   # half resolution
    target = np.array([0.20, 0.03, 0.0, 1.0])
    T_cam_base = np.linalg.inv(cc.gripper_pose(q) @ X)
    pc = (T_cam_base @ target)[:3]
    half = loaded.scaled(640, 360)
    uv, _ = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), half.K, np.array(half.dist))
    x, y = p2t(*uv.ravel())
    assert (x, y) == pytest.approx((0.20, 0.03), abs=2e-4)


def test_new_pose_and_view_rules():
    G = cc.gripper_pose([0, -20, 30, 70, 0])
    assert not tool.is_new_pose(G, [G])
    assert tool.is_new_pose(cc.gripper_pose([0, -20, 30, 70, 20]), [G])           # rolled 20 deg
    c = cc._project(np.linalg.inv(np.eye(4)) @ transform(None, (-0.1, -0.06, 0.45)), TRUE, cc.board_points())
    assert not tool.is_new_view(c, [c], 640, cc.PATTERN)
    assert tool.is_new_view(c + 100, [c], 640, cc.PATTERN)
