"""
Ultra-Optimized Raycast Sensor Array & Observation Engine.
Zero-allocation buffer reuse, direct analytical raycasting, and selective ray visualization.
"""

from __future__ import annotations
import math
from typing import List, Tuple, Optional
import numpy as np
from src.core.vector import Vec2
from src.physics.rigid_body import AircraftPhysics
from src.environment.obstacle import BaseObstacle, PipeGate, MovingPipeGate, RotatingBarrier
from src.config import (
    SENSOR_RAY_COUNT,
    SENSOR_ANGLES_DEG,
    SENSOR_MAX_RANGE,
    CEILING_Y,
    FLOOR_Y,
    DEFAULT_OBSTACLE_SPACING,
    NN_INPUT_SIZE,
)


class SensorArray:
    """Multi-ray rangefinder sensor array with zero heap allocations in inner loops."""

    def __init__(
        self,
        ray_angles_deg: Optional[List[float]] = None,
        max_range: float = SENSOR_MAX_RANGE,
    ) -> None:
        self.ray_angles_deg: List[float] = ray_angles_deg or SENSOR_ANGLES_DEG
        self.ray_angles_rad: List[float] = [math.radians(a) for a in self.ray_angles_deg]
        self.max_range: float = max_range
        self.last_rays: List[Tuple[Vec2, Vec2, float]] = []
        self.prev_ray_fractions: np.ndarray = np.ones(SENSOR_RAY_COUNT, dtype=np.float32)
        # Pre-allocated reusable observation buffer
        self._obs_buf: np.ndarray = np.zeros(NN_INPUT_SIZE, dtype=np.float32)

    def reset(self) -> None:
        self.last_rays.clear()
        self.prev_ray_fractions.fill(1.0)
        self._obs_buf.fill(0.0)

    def get_observation(
        self,
        agent: AircraftPhysics,
        obstacles: List[BaseObstacle],
        record_rays: bool = False,
    ) -> np.ndarray:
        """
        Compute the 20-dimensional normalized observation vector into pre-allocated memory.
        """
        if not agent.is_alive:
            self._obs_buf.fill(0.0)
            return self._obs_buf

        px = agent.pos.x
        py = agent.pos.y
        agent_angle = agent.angle

        if record_rays:
            self.last_rays.clear()

        # Fast spatial slice: only 2 obstacles in front of agent
        nearby_obstacles: List[BaseObstacle] = []
        max_lookahead = px + self.max_range + 20.0
        for obs in obstacles:
            ox = obs.x
            ow = getattr(obs, 'width', 65.0)
            if ox + ow < px - 25.0:
                continue
            if ox > max_lookahead:
                break
            nearby_obstacles.append(obs)
            if len(nearby_obstacles) >= 2:
                break

        # 1. Raycast distances
        for idx, angle_offset in enumerate(self.ray_angles_rad):
            ray_rad = agent_angle + angle_offset
            rdx = math.cos(ray_rad)
            rdy = math.sin(ray_rad)

            min_dist = self.max_range

            # Analytical Ceiling Test
            if rdy < -1e-5:
                t_ceil = (CEILING_Y - py) / rdy
                if 0.0 <= t_ceil < min_dist:
                    min_dist = t_ceil

            # Analytical Floor Test
            elif rdy > 1e-5:
                t_floor = (FLOOR_Y - py) / rdy
                if 0.0 <= t_floor < min_dist:
                    min_dist = t_floor

            # Obstacle tests
            for obs in nearby_obstacles:
                if isinstance(obs, PipeGate):
                    ox = obs.x
                    ow = obs.width
                    t_top = _fast_ray_aabb(px, py, rdx, rdy, ox, 0.0, ox + ow, obs.top_edge, min_dist)
                    if t_top is not None and t_top < min_dist:
                        min_dist = t_top

                    t_bot = _fast_ray_aabb(px, py, rdx, rdy, ox, obs.bottom_edge, ox + ow, FLOOR_Y, min_dist)
                    if t_bot is not None and t_bot < min_dist:
                        min_dist = t_bot

                elif isinstance(obs, RotatingBarrier):
                    hit = obs.raycast(agent.pos, Vec2(rdx, rdy), min_dist)
                    if hit is not None and hit[0] < min_dist:
                        min_dist = hit[0]

            hit_fraction = min_dist / self.max_range
            self._obs_buf[idx] = hit_fraction

            # Delta-Ray (temporal derivative)
            prev_f = self.prev_ray_fractions[idx]
            d_ray = (hit_fraction - prev_f) * 10.0
            self._obs_buf[7 + idx] = -1.0 if d_ray < -1.0 else (1.0 if d_ray > 1.0 else d_ray)
            self.prev_ray_fractions[idx] = hit_fraction

            if record_rays:
                hit_pt = Vec2(px + rdx * min_dist, py + rdy * min_dist)
                self.last_rays.append((agent.pos, hit_pt, hit_fraction))

        # 2. Extract kinematics and upcoming gate geometry
        gate_vy = 0.0
        if nearby_obstacles:
            next_obs = nearby_obstacles[0]
            gap_x, gap_y = next_obs.get_gap_center()
            norm_gap_dx = max(0.0, min(1.0, (gap_x - px) / DEFAULT_OBSTACLE_SPACING))
            norm_gap_dy = max(-1.0, min(1.0, (gap_y - py) / 250.0))

            if isinstance(next_obs, MovingPipeGate):
                gate_vy = math.cos(next_obs.time * next_obs.frequency * 2.0 * math.pi + next_obs.phase) * (next_obs.amplitude * next_obs.frequency * 2.0 * math.pi)
                gate_vy = max(-1.0, min(1.0, gate_vy / 180.0))
        else:
            norm_gap_dx = 1.0
            norm_gap_dy = 0.0

        norm_vy = max(-1.0, min(1.0, agent.vel.y / 350.0))
        norm_vx = max(-1.0, min(1.0, (agent.vel.x - 200.0) / 200.0))
        sin_angle = math.sin(agent_angle)

        self._obs_buf[14] = norm_vy
        self._obs_buf[15] = norm_vx
        self._obs_buf[16] = sin_angle
        self._obs_buf[17] = norm_gap_dx
        self._obs_buf[18] = norm_gap_dy
        self._obs_buf[19] = gate_vy

        return self._obs_buf


def _fast_ray_aabb(
    px: float, py: float, rdx: float, rdy: float,
    xmin: float, ymin: float, xmax: float, ymax: float,
    max_dist: float
) -> Optional[float]:
    """Inlined fast slab ray-AABB test with zero heap allocations."""
    if xmin <= px <= xmax and ymin <= py <= ymax:
        return 0.0

    tmin = 0.0
    tmax = max_dist

    if abs(rdx) > 1e-8:
        tx1 = (xmin - px) / rdx
        tx2 = (xmax - px) / rdx
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
        if tx1 > tmin:
            tmin = tx1
        if tx2 < tmax:
            tmax = tx2
        if tmin > tmax:
            return None
    elif px < xmin or px > xmax:
        return None

    if abs(rdy) > 1e-8:
        ty1 = (ymin - py) / rdy
        ty2 = (ymax - py) / rdy
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
        if ty1 > tmin:
            tmin = ty1
        if ty2 < tmax:
            tmax = ty2
        if tmin > tmax:
            return None
    elif py < ymin or py > ymax:
        return None

    if tmax >= tmin and tmin >= 0.0:
        return tmin
    return None
