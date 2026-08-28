"""
Collision Detection & Classification System.
Audits collisions between aircraft and various obstacle geometries.
"""

from enum import Enum
from typing import Optional, List, Tuple
from src.core.vector import Vec2, circle_aabb_collision
from src.physics.rigid_body import AircraftPhysics


class DeathReason(str, Enum):
    CEILING_COLLISION = "CEILING_COLLISION"
    FLOOR_COLLISION = "FLOOR_COLLISION"
    FRONT_COLLISION = "FRONT_COLLISION"
    TOP_PIPE_COLLISION = "TOP_PIPE_COLLISION"
    BOTTOM_PIPE_COLLISION = "BOTTOM_PIPE_COLLISION"
    LIP_CORNER_COLLISION = "LIP_CORNER_COLLISION"
    MOVING_BARRIER_COLLISION = "MOVING_BARRIER_COLLISION"
    ROTATING_BARRIER_COLLISION = "ROTATING_BARRIER_COLLISION"
    STALL_TIMEOUT = "STALL_TIMEOUT"


def check_agent_obstacle_collision(agent: AircraftPhysics, obstacles: List) -> bool:
    """
    Check if an agent collides with any active obstacle in the world.
    If a collision occurs, mark the agent as dead with the specific death category.
    """
    if not agent.is_alive:
        return False

    agent_pos = agent.pos
    r = agent.radius

    for obs in obstacles:
        # Optimization: skip obstacles far behind or ahead
        if obs.x + getattr(obs, 'width', 100.0) + 50.0 < agent_pos.x:
            continue
        if obs.x - 50.0 > agent_pos.x + r:
            break

        # Delegate collision check to obstacle instance
        if obs.collides_with_circle(agent_pos, r):
            death_type = obs.classify_collision(agent_pos, r)
            agent.kill(death_type)
            return True

    return False
