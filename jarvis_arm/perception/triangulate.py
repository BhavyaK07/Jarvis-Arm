"""Where is an object in 3-D, from two looks at it?

A detector gives a pixel. One pixel is a RAY from the camera, not a point: the
object could be anywhere along it. The old trick (intersect the ray with the
table) is fine for flat things but puts tall things too far away, because a
detector points at the object's middle, which is above the table.

Two looks from different places give two rays; where they (nearly) cross is the
object's middle. Its height above the table then tells us how tall it is.

    ray = pixel_ray(pixel_to_table, u, v, table_z)      # from any calibrated camera pose
    hit = triangulate(ray_from_scan, ray_from_close_up)  # None if the views are too alike
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

Ray = tuple[tuple[float, float, float], tuple[float, float, float]]   # two points on it

RAY_SPAN_M = 0.10            # second point this far above the first
MIN_ANGLE_DEG = 8.0          # views closer than this give a mushy crossing point
MAX_GAP_M = 0.008            # rays further apart than this: the object moved between looks
                             # (or two different objects); exact sim views cross within 0.1 mm


def pixel_ray(pixel_to_table: Callable, u: float, v: float, table_z: float) -> Ray | None:
    """The viewing ray through pixel (u, v) as two 3-D points (table height and
    RAY_SPAN_M above it). None if either projection fails (pixel looks at the sky,
    or this camera model can't project onto other heights)."""
    try:
        a = pixel_to_table(u, v, table_z)
        b = pixel_to_table(u, v, table_z + RAY_SPAN_M)
    except TypeError:                     # a pixel_to_table without the height argument
        return None
    if a is None or b is None:
        return None
    return (a[0], a[1], table_z), (b[0], b[1], table_z + RAY_SPAN_M)


@dataclass
class Crossing:
    point: np.ndarray        # midpoint of the closest approach of the two rays
    gap_m: float             # how close the rays come
    angle_deg: float         # angle between them (bigger = better conditioned)


def triangulate(r1: Ray | None, r2: Ray | None) -> Crossing | None:
    """Closest-approach midpoint of two rays, or None if they are nearly parallel
    or miss each other by more than MAX_GAP_M."""
    if r1 is None or r2 is None:
        return None
    p1, q1 = (np.asarray(p, float) for p in r1)
    p2, q2 = (np.asarray(p, float) for p in r2)
    d1, d2 = q1 - p1, q2 - p2
    d1 /= np.linalg.norm(d1)
    d2 /= np.linalg.norm(d2)
    angle = math.degrees(math.acos(min(1.0, abs(float(d1 @ d2)))))
    if angle < MIN_ANGLE_DEG:
        return None
    # minimise |(p1 + s d1) - (p2 + t d2)|
    w = p1 - p2
    b = float(d1 @ d2)
    d, e = float(d1 @ w), float(d2 @ w)
    den = 1.0 - b * b
    s = (b * e - d) / den
    t = (e - b * d) / den
    c1, c2 = p1 + s * d1, p2 + t * d2
    gap = float(np.linalg.norm(c1 - c2))
    if gap > MAX_GAP_M:
        return None
    return Crossing((c1 + c2) / 2, gap, angle)


def point_at_height(ray: Ray | None, z: float) -> tuple[float, float] | None:
    """(x, y) where the viewing ray passes height z. A scan sighting projected onto
    the table puts a tall object too far out; at the object's mid-height it's right."""
    if ray is None:
        return None
    (x1, y1, z1), (x2, y2, z2) = ray
    if abs(z2 - z1) < 1e-9:
        return None
    s = (z - z1) / (z2 - z1)
    return x1 + s * (x2 - x1), y1 + s * (y2 - y1)
