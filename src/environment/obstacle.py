"""
Obstacle Primitives and Dynamic Course Elements.
Defines static pipe gates, moving hazards, rotating barriers, and collision geometry.
"""

from __future__ import annotations
import math
from typing import Optional, Tuple, List
from src.core.vector import (
    Vec2,
    ray_aabb_intersection,
    ray_line_segment_intersection,
    circle_aabb_collision,
)
from src.config import (
    WORLD_HEIGHT,
    CEILING_Y,
    FLOOR_Y,
    DEFAULT_GAP_SIZE,
    DEFAULT_OBSTACLE_WIDTH,
)
from src.physics.collision import DeathReason


class BaseObstacle:
    """Base class for all environment obstacles."""

    def __init__(self, x: float, width: float = DEFAULT_OBSTACLE_WIDTH) -> None:
        self.x: float = x
        self.width: float = width
        self.passed: bool = False

    def update(self, dt: float) -> None:
        """Update any temporal animation or motion."""
        pass

    def collides_with_circle(self, center: Vec2, radius: float) -> bool:
        raise NotImplementedError

    def classify_collision(self, center: Vec2, radius: float) -> str:
        raise NotImplementedError

    def raycast(self, ro: Vec2, rd: Vec2, max_dist: float) -> Optional[Tuple[float, Vec2, Vec2]]:
        raise NotImplementedError

    def get_gap_center(self) -> Tuple[float, float]:
        """Returns (gap_center_x, gap_center_y)."""
        return (self.x + self.width * 0.5, WORLD_HEIGHT * 0.5)


class PipeGate(BaseObstacle):
    """
    Standard vertical gate obstacle consisting of top and bottom rectangular pillars
    separated by an open navigable gap.
    """

    def __init__(
        self,
        x: float,
        gap_y: float,
        gap_size: float = DEFAULT_GAP_SIZE,
        width: float = DEFAULT_OBSTACLE_WIDTH,
    ) -> None:
        super().__init__(x, width)
        self.gap_y: float = gap_y
        self.gap_size: float = gap_size

        # Derived AABB bounds
        # Top pipe: from CEILING_Y to top_edge
        self.top_edge: float = self.gap_y - self.gap_size * 0.5
        # Bottom pipe: from bottom_edge to FLOOR_Y
        self.bottom_edge: float = self.gap_y + self.gap_size * 0.5

    def update(self, dt: float) -> None:
        pass

    def get_gap_center(self) -> Tuple[float, float]:
        return (self.x + self.width * 0.5, self.gap_y)

    def collides_with_circle(self, center: Vec2, radius: float) -> bool:
        # Check top pipe AABB
        if circle_aabb_collision(center, radius, self.x, 0.0, self.x + self.width, self.top_edge):
            return True
        # Check bottom pipe AABB
        if circle_aabb_collision(center, radius, self.x, self.bottom_edge, self.x + self.width, WORLD_HEIGHT):
            return True
        return False

    def classify_collision(self, center: Vec2, radius: float) -> str:
        if center.y <= self.top_edge:
            if abs(center.y - self.top_edge) <= radius and center.x >= self.x:
                return DeathReason.LIP_CORNER_COLLISION.value
            return DeathReason.TOP_PIPE_COLLISION.value
        elif center.y >= self.bottom_edge:
            if abs(center.y - self.bottom_edge) <= radius and center.x >= self.x:
                return DeathReason.LIP_CORNER_COLLISION.value
            return DeathReason.BOTTOM_PIPE_COLLISION.value
        else:
            return DeathReason.FRONT_COLLISION.value

    def raycast(self, ro: Vec2, rd: Vec2, max_dist: float) -> Optional[Tuple[float, Vec2, Vec2]]:
        # Raycast against top pipe AABB
        hit_top = ray_aabb_intersection(ro, rd, self.x, 0.0, self.x + self.width, self.top_edge, max_dist)
        # Raycast against bottom pipe AABB
        hit_bottom = ray_aabb_intersection(ro, rd, self.x, self.bottom_edge, self.x + self.width, WORLD_HEIGHT, max_dist)

        if hit_top and hit_bottom:
            return hit_top if hit_top[0] < hit_bottom[0] else hit_bottom
        return hit_top or hit_bottom


class MovingPipeGate(PipeGate):
    """
    Vertically oscillating gate that shifts up and down sinusoidally.
    """

    def __init__(
        self,
        x: float,
        base_gap_y: float,
        gap_size: float = DEFAULT_GAP_SIZE,
        width: float = DEFAULT_OBSTACLE_WIDTH,
        amplitude: float = 80.0,
        frequency: float = 1.2,
        phase: float = 0.0,
    ) -> None:
        super().__init__(x, base_gap_y, gap_size, width)
        self.base_gap_y: float = base_gap_y
        self.amplitude: float = amplitude
        self.frequency: float = frequency
        self.phase: float = phase
        self.time: float = 0.0

    def update(self, dt: float) -> None:
        self.time += dt
        offset = math.sin(self.time * self.frequency * 2.0 * math.pi + self.phase) * self.amplitude
        self.gap_y = self.base_gap_y + offset
        self.top_edge = self.gap_y - self.gap_size * 0.5
        self.bottom_edge = self.gap_y + self.gap_size * 0.5

    def classify_collision(self, center: Vec2, radius: float) -> str:
        return DeathReason.MOVING_BARRIER_COLLISION.value


class RotatingBarrier(BaseObstacle):
    """
    A rotating crossbar / paddle obstacle located in the center of a corridor.
    """

    def __init__(
        self,
        x: float,
        center_y: float,
        length: float = 160.0,
        thickness: float = 24.0,
        rotation_speed: float = 1.5,
    ) -> None:
        super().__init__(x, thickness)
        self.center: Vec2 = Vec2(x, center_y)
        self.length: float = length
        self.thickness: float = thickness
        self.rotation_speed: float = rotation_speed
        self.angle: float = 0.0

    def update(self, dt: float) -> None:
        self.angle = (self.angle + self.rotation_speed * dt) % (2.0 * math.pi)

    def get_gap_center(self) -> Tuple[float, float]:
        return (self.center.x, self.center.y)

    def _get_endpoints(self) -> Tuple[Vec2, Vec2]:
        dx = math.cos(self.angle) * (self.length * 0.5)
        dy = math.sin(self.angle) * (self.length * 0.5)
        p1 = Vec2(self.center.x - dx, self.center.y - dy)
        p2 = Vec2(self.center.x + dx, self.center.y + dy)
        return p1, p2

    def collides_with_circle(self, center: Vec2, radius: float) -> bool:
        p1, p2 = self._get_endpoints()
        # Distance from point to line segment
        seg_vec = p2 - p1
        seg_len_sq = seg_vec.length_sq()
        if seg_len_sq < 1e-6:
            return center.distance_to_sq(p1) <= (radius + self.thickness * 0.5) ** 2

        t = max(0.0, min(1.0, (center - p1).dot(seg_vec) / seg_len_sq))
        projection = p1 + seg_vec * t
        return center.distance_to_sq(projection) <= (radius + self.thickness * 0.5) ** 2

    def classify_collision(self, center: Vec2, radius: float) -> str:
        return DeathReason.ROTATING_BARRIER_COLLISION.value

    def raycast(self, ro: Vec2, rd: Vec2, max_dist: float) -> Optional[Tuple[float, Vec2, Vec2]]:
        p1, p2 = self._get_endpoints()
        return ray_line_segment_intersection(ro, rd, p1, p2, max_dist)
