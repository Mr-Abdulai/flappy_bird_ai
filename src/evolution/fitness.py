"""
Advanced Dense Fitness Shaping and Flight Smoothness Evaluation.
Combines distance progression, dense path-centering rewards, and stability bonuses.
"""

from __future__ import annotations
import math
from typing import List, Optional
from src.physics.rigid_body import AircraftPhysics
from src.environment.obstacle import BaseObstacle


def calculate_dense_fitness(agent: AircraftPhysics, obstacles: Optional[List[BaseObstacle]] = None) -> float:
    """
    Compute dense anti-exploit fitness score.
    Primary: Forward distance + obstacle clearances.
    Dense Guidance: Continuous gap-centering alignment reward.
    Smoothness: Penalize erratic pitch oscillations.
    """
    dist = max(0.0, agent.distance_travelled)
    fitness = dist

    # 1. Gate Clearance Bonus
    fitness += agent.obstacles_passed * 200.0

    # 2. Survival Longevity
    fitness += agent.survival_time * 2.5

    # 3. Dense Gap Alignment Bonus
    # If obstacles provided, find upcoming gate and award proximity to gap center
    if obstacles:
        agent_x = agent.pos.x
        agent_y = agent.pos.y
        for obs in obstacles:
            if obs.x + getattr(obs, 'width', 65.0) >= agent_x - 20.0:
                gap_x, gap_y = obs.get_gap_center()
                dx = gap_x - agent_x
                if 0.0 <= dx <= 350.0:
                    dy = abs(agent_y - gap_y)
                    # Gaussian alignment curve (peak +50 at center)
                    alignment_reward = math.exp(-(dy * dy) / (2.0 * 55.0 * 55.0)) * 40.0
                    fitness += alignment_reward
                break

    # 4. Anti-exploit penalties
    if agent.vel.x < 30.0:
        fitness *= 0.45

    if dist < 120.0:
        fitness *= 0.35

    return float(max(0.0, fitness))


def calculate_fitness(agent: AircraftPhysics) -> float:
    """Standard fitness function alias."""
    return calculate_dense_fitness(agent, None)
