"""
Unit tests for physics, aerodynamics, drag, and collision routines.
"""

import math
import pytest
from src.core.vector import Vec2, ray_line_segment_intersection, circle_aabb_collision
from src.physics.rigid_body import AircraftPhysics
from src.physics.collision import DeathReason
from src.environment.obstacle import PipeGate


def test_vec2_operations():
    v1 = Vec2(3.0, 4.0)
    assert v1.length() == 5.0
    v2 = Vec2(1.0, 2.0)
    v3 = v1 + v2
    assert v3.x == 4.0 and v3.y == 6.0
    v_norm = v1.normalized()
    assert abs(v_norm.length() - 1.0) < 1e-6


def test_ray_line_intersection():
    ro = Vec2(0.0, 0.0)
    rd = Vec2(1.0, 0.0)
    p1 = Vec2(10.0, -5.0)
    p2 = Vec2(10.0, 5.0)
    hit = ray_line_segment_intersection(ro, rd, p1, p2, 20.0)
    assert hit is not None
    dist, pt, normal = hit
    assert abs(dist - 10.0) < 1e-5
    assert abs(pt.x - 10.0) < 1e-5
    assert abs(pt.y - 0.0) < 1e-5


def test_circle_aabb_collision():
    center = Vec2(50.0, 50.0)
    radius = 10.0
    # Box overlapping circle
    assert circle_aabb_collision(center, radius, 45.0, 45.0, 60.0, 60.0)
    # Box far away
    assert not circle_aabb_collision(center, radius, 100.0, 100.0, 120.0, 120.0)


def test_aircraft_physics_gravity_and_thrust():
    plane = AircraftPhysics(x=100.0, y=300.0)
    initial_y = plane.pos.y

    # Update without thrust: should fall under gravity
    plane.update(0.1)
    assert plane.pos.y > initial_y
    assert plane.vel.y > 0

    # Apply thrust upwards
    plane.angle = -math.pi / 4.0  # Pointing up-right
    plane.apply_actions(thrust=1.0, turn_up=0.0, turn_down=0.0)
    plane.update(0.1)
    assert plane.thrust_active


def test_pipe_gate_collision():
    gate = PipeGate(x=200.0, gap_y=360.0, gap_size=180.0, width=60.0)
    # Inside the safe gap
    assert not gate.collides_with_circle(Vec2(230.0, 360.0), 10.0)
    # Hitting top pipe
    assert gate.collides_with_circle(Vec2(230.0, 100.0), 10.0)
    # Hitting bottom pipe
    assert gate.collides_with_circle(Vec2(230.0, 600.0), 10.0)
