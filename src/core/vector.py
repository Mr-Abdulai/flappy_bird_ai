"""
Vector and Geometric Mathematics Utilities for 2D Simulation.
Provides fast 2D vector operations and ray/circle/AABB intersection algorithms.
"""

from __future__ import annotations
import math
from typing import Optional, Tuple, List


class Vec2:
    __slots__ = ('x', 'y')

    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)

    def __repr__(self) -> str:
        return f"Vec2({self.x:.2f}, {self.y:.2f})"

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __truediv__(self, scalar: float) -> Vec2:
        if scalar == 0.0:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> Vec2:
        return Vec2(-self.x, -self.y)

    def length_sq(self) -> float:
        return self.x * self.x + self.y * self.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> Vec2:
        l = self.length()
        if l < 1e-8:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / l, self.y / l)

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Vec2) -> float:
        """2D cross product scalar (z component)."""
        return self.x * other.y - self.y * other.x

    def distance_to(self, other: Vec2) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance_to_sq(self, other: Vec2) -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return dx * dx + dy * dy

    def rotated(self, angle_rad: float) -> Vec2:
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        return Vec2(self.x * cos_a - self.y * sin_a, self.x * sin_a + self.y * cos_a)

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def as_int_tuple(self) -> Tuple[int, int]:
        return (int(round(self.x)), int(round(self.y)))


def ray_line_segment_intersection(
    ro: Vec2, rd: Vec2, p1: Vec2, p2: Vec2, max_dist: float
) -> Optional[Tuple[float, Vec2, Vec2]]:
    """
    Intersect a ray (origin ro, normalized direction rd, max distance max_dist)
    with a line segment p1 -> p2.
    Returns: (distance, hit_point, normal) if hit, else None.
    """
    v1 = ro - p1
    v2 = p2 - p1
    v3 = Vec2(-rd.y, rd.x)

    dot = v2.dot(v3)
    if abs(dot) < 1e-8:
        return None

    t1 = v2.cross(v1) / dot
    t2 = v1.dot(v3) / dot

    if t1 >= 0.0 and t1 <= max_dist and 0.0 <= t2 <= 1.0:
        hit_pt = ro + rd * t1
        # Normal of segment p1->p2
        seg_dir = (p2 - p1).normalized()
        normal = Vec2(-seg_dir.y, seg_dir.x)
        # Ensure normal faces against ray direction
        if normal.dot(rd) > 0:
            normal = -normal
        return (t1, hit_pt, normal)

    return None


def ray_aabb_intersection(
    ro: Vec2, rd: Vec2, x_min: float, y_min: float, x_max: float, y_max: float, max_dist: float
) -> Optional[Tuple[float, Vec2, Vec2]]:
    """
    Intersect ray with an Axis-Aligned Bounding Box (AABB).
    Returns (distance, hit_point, normal) if hit, else None.
    """
    # Quick check if ray origin is inside AABB
    if x_min <= ro.x <= x_max and y_min <= ro.y <= y_max:
        return (0.0, Vec2(ro.x, ro.y), -rd)

    # 4 boundary segments of the AABB
    segments = [
        (Vec2(x_min, y_min), Vec2(x_max, y_min), Vec2(0, -1)),  # Top
        (Vec2(x_max, y_min), Vec2(x_max, y_max), Vec2(1, 0)),   # Right
        (Vec2(x_max, y_max), Vec2(x_min, y_max), Vec2(0, 1)),   # Bottom
        (Vec2(x_min, y_max), Vec2(x_min, y_min), Vec2(-1, 0)),  # Left
    ]

    closest_hit: Optional[Tuple[float, Vec2, Vec2]] = None
    min_d = max_dist

    for p1, p2, normal in segments:
        hit = ray_line_segment_intersection(ro, rd, p1, p2, min_d)
        if hit is not None:
            d, pt, _ = hit
            if d < min_d:
                min_d = d
                closest_hit = (d, pt, normal)

    return closest_hit


def circle_aabb_collision(
    circle_center: Vec2, radius: float, x_min: float, y_min: float, x_max: float, y_max: float
) -> bool:
    """Check if a circle collides with an AABB."""
    # Find closest point on AABB to circle center
    closest_x = max(x_min, min(circle_center.x, x_max))
    closest_y = max(y_min, min(circle_center.y, y_max))

    dx = circle_center.x - closest_x
    dy = circle_center.y - closest_y

    return (dx * dx + dy * dy) <= (radius * radius)
