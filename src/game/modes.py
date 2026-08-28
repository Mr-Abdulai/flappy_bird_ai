"""
Game Modes and State Machine.
Implements Evolution Mode, Manual Pilot Mode, and Human vs AI Ghost Race.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional, Dict, Any
import pygame

from src.evolution.population import Agent
from src.physics.rigid_body import AircraftPhysics
from src.neural.genome import Genome
from src.simulation.world import SimulationWorld
from src.environment.generator import Difficulty


class GameModeType(str, Enum):
    EVOLUTION = "EVOLUTION"
    MANUAL_PILOT = "MANUAL_PILOT"
    HUMAN_VS_AI = "HUMAN_VS_AI"


class ModeManager:
    """Coordinates active game mode logic and state transitions."""

    def __init__(self, world: SimulationWorld) -> None:
        self.world: SimulationWorld = world
        self.active_mode: GameModeType = GameModeType.EVOLUTION

        # Manual Pilot Agent
        self.manual_agent: Agent = Agent(agent_id=999)
        self.manual_score: float = 0.0
        self.manual_best_dist: float = 0.0
        self.manual_gates: int = 0

        # AI Ghost Agent for Human vs AI Race
        self.ghost_ai_agent: Agent = Agent(agent_id=888)
        self.ai_race_dist: float = 0.0
        self.ai_race_gates: int = 0

    def set_mode(self, mode: GameModeType) -> None:
        """Switch game mode and initialize required agents."""
        self.active_mode = mode

        if mode == GameModeType.MANUAL_PILOT:
            self.manual_agent.reset(x=100.0, y=360.0)
            self.world.reset_course()

        elif mode == GameModeType.HUMAN_VS_AI:
            self.manual_agent.reset(x=100.0, y=360.0)
            # Equip AI ghost with all-time best genome
            if self.world.population.all_time_best_genome:
                self.ghost_ai_agent.set_genome(self.world.population.all_time_best_genome.clone())
            self.ghost_ai_agent.reset(x=100.0, y=360.0)
            self.world.reset_course()

    def handle_manual_input(self) -> None:
        """Process keyboard controls for the manual player aircraft."""
        if not self.manual_agent.physics.is_alive:
            return

        keys = pygame.key.get_pressed()
        thrust = 1.0 if (keys[pygame.K_w] or keys[pygame.K_SPACE] or keys[pygame.K_UP]) else 0.0
        turn_up = 1.0 if (keys[pygame.K_a] or keys[pygame.K_LEFT]) else 0.0
        turn_down = 1.0 if (keys[pygame.K_d] or keys[pygame.K_RIGHT]) else 0.0

        self.manual_agent.physics.apply_actions(thrust=thrust, turn_up=turn_up, turn_down=turn_down)

    def step(self, dt: float) -> None:
        """Step active mode logic."""
        if self.active_mode == GameModeType.EVOLUTION:
            self.world.step(dt)

        elif self.active_mode == GameModeType.MANUAL_PILOT:
            # Step human aircraft physics
            self.handle_manual_input()
            self.manual_agent.physics.update(dt)
            self.manual_best_dist = max(self.manual_best_dist, self.manual_agent.physics.distance_travelled)
            self.manual_gates = self.manual_agent.physics.obstacles_passed

            # Check collisions & gate clearance
            if self.manual_agent.physics.is_alive:
                for obs in self.world.obstacles:
                    obs.update(dt)
                    if obs.collides_with_circle(self.manual_agent.physics.pos, self.manual_agent.physics.radius):
                        self.manual_agent.physics.kill(obs.classify_collision(self.manual_agent.physics.pos, self.manual_agent.physics.radius))
                    elif self.manual_agent.physics.pos.x > obs.get_gap_center()[0] and not obs.passed:
                        obs.passed = True
                        self.manual_agent.physics.obstacles_passed += 1

        elif self.active_mode == GameModeType.HUMAN_VS_AI:
            # 1. Step Human Pilot
            self.handle_manual_input()
            self.manual_agent.physics.update(dt)
            self.manual_best_dist = max(self.manual_best_dist, self.manual_agent.physics.distance_travelled)
            self.manual_gates = self.manual_agent.physics.obstacles_passed

            # 2. Step AI Ghost
            if self.ghost_ai_agent.physics.is_alive:
                self.ghost_ai_agent.step(self.world.obstacles, dt)
                self.ai_race_dist = self.ghost_ai_agent.physics.distance_travelled
                self.ai_race_gates = self.ghost_ai_agent.physics.obstacles_passed

            # Update obstacles
            for obs in self.world.obstacles:
                obs.update(dt)
                if self.manual_agent.physics.is_alive and obs.collides_with_circle(self.manual_agent.physics.pos, self.manual_agent.physics.radius):
                    self.manual_agent.physics.kill("HUMAN_COLLISION")
