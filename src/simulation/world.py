"""
Simulation World Coordinator.
Orchestrates environment obstacles, population physics, timeouts, and death analytics.
"""

from __future__ import annotations
from typing import List, Dict, Optional, Any
from collections import defaultdict
from src.core.vector import Vec2
from src.evolution.population import Population, Agent
from src.environment.generator import TrackGenerator, Difficulty
from src.environment.obstacle import BaseObstacle
from src.config import (
    DEFAULT_POPULATION_SIZE,
    GENERATION_TIMEOUT_SECONDS,
)


class SimulationWorld:
    """Coordinates the population, dynamic course environment, and evolutionary cycle."""

    def __init__(
        self,
        population_size: int = DEFAULT_POPULATION_SIZE,
        seed: int = 42,
        difficulty: Difficulty = Difficulty.NORMAL,
    ) -> None:
        self.seed: int = seed
        self.difficulty: Difficulty = difficulty
        self.generator: TrackGenerator = TrackGenerator(seed=seed, difficulty=difficulty)
        self.obstacles: List[BaseObstacle] = self.generator.generate_track(150)

        self.population: Population = Population(size=population_size)
        self.generation_timeout: float = GENERATION_TIMEOUT_SECONDS
        self.is_paused: bool = False
        self.total_simulated_time: float = 0.0

        # Death reason statistics {reason: count}
        self.death_statistics: Dict[str, int] = defaultdict(int)
        self.history_metrics: List[Dict[str, Any]] = []

        # Event flags for animations
        self.newly_dead_events: List[Vec2] = []
        self.just_evolved: bool = False

    def set_seed(self, seed: int) -> None:
        """Regenerate environment course with a specific seed."""
        self.seed = seed
        self.generator.set_seed(seed)
        self.obstacles = self.generator.generate_track(150)

    def set_difficulty(self, difficulty: Difficulty) -> None:
        """Set course difficulty and regenerate track."""
        self.difficulty = difficulty
        self.generator.difficulty = difficulty
        self.obstacles = self.generator.generate_track(150)

    def reset_course(self) -> None:
        """Reset all obstacles and re-initialize agent positions."""
        self.obstacles = self.generator.generate_track(150)
        for agent in self.population.agents:
            agent.reset()

    def step(self, dt: float) -> bool:
        """
        Step simulation by dt.
        Returns True if generation evolved on this step, False otherwise.
        """
        self.just_evolved = False
        self.newly_dead_events.clear()

        if self.is_paused:
            return False

        self.total_simulated_time += dt

        # 1. Update dynamic obstacles (moving, rotating)
        for obs in self.obstacles:
            obs.update(dt)

        # Snapshot alive status before step
        alive_before = {a.agent_id: a.physics.is_alive for a in self.population.agents}

        # 2. Step population agents
        self.population.step(self.obstacles, dt)

        # 3. Audit deaths and collect event locations for visual explosions
        for agent in self.population.agents:
            if alive_before.get(agent.agent_id, False) and not agent.physics.is_alive:
                self.newly_dead_events.append(Vec2(agent.physics.pos.x, agent.physics.pos.y))
                if agent.physics.death_reason:
                    self.death_statistics[agent.physics.death_reason] += 1

        # 4. Check generation end conditions (all dead or timed out)
        timeout_reached = self.population.generation_time >= self.generation_timeout
        generation_ended = self.population.is_extinct or timeout_reached

        if generation_ended:
            if timeout_reached:
                for agent in self.population.agents:
                    if agent.physics.is_alive:
                        agent.physics.kill("TIMEOUT_SURVIVED")
                        self.death_statistics["TIMEOUT_SURVIVED"] += 1

            stats = self.population.evolve_next_generation()
            self.history_metrics.append(stats)
            self.generator.current_generation = self.population.generation
            self.obstacles = self.generator.generate_track(150)
            self.just_evolved = True
            return True

        return False

    def force_next_generation(self) -> Dict[str, Any]:
        """Manually trigger immediate evolution to next generation."""
        for agent in self.population.agents:
            if agent.physics.is_alive:
                agent.physics.kill("MANUAL_FORCE_NEXT")
        stats = self.population.evolve_next_generation()
        self.history_metrics.append(stats)
        self.generator.current_generation = self.population.generation
        self.obstacles = self.generator.generate_track(150)
        self.just_evolved = True
        return stats

