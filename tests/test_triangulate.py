"""perception/triangulate helpers (no sim needed)."""
import math

from jarvis_arm.perception.triangulate import point_at_height


def test_point_at_height_pulls_a_tall_object_back_in():
    # camera at (0, 0, 0.30) looking out and down at a cup's middle, 4 cm up, 30 cm out
    cam, mid = (0.0, 0.0, 0.30), (0.30, 0.0, 0.04)
    d = [m - c for m, c in zip(mid, cam)]
    on_table = [c + d_ * (0.0 - cam[2]) / d[2] for c, d_ in zip(cam, d)]
    ray = (tuple(on_table), tuple(on_table[i] - 0.1 * d[i] / d[2] for i in range(3)))
    assert on_table[0] > 0.34                                   # the table hit: several cm too far out
    x, y = point_at_height(ray, 0.04)
    assert math.isclose(x, 0.30, abs_tol=1e-9) and abs(y) < 1e-9


def test_point_at_height_rejects_flat_or_missing_rays():
    assert point_at_height(None, 0.04) is None
    assert point_at_height(((0, 0, 0.1), (1, 0, 0.1)), 0.04) is None
