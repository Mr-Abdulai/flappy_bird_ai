"""
Procedural Obstacle Course Generator with Curriculum Learning & Seed Determinism.
Supports progressive difficulty scaling across generational milestones.
"""

from __future__ import annotations
import random
from enum import Enum
from typing import List, Optional, Tuple
from src.environment.obstacle import BaseObstacle, PipeGate, MovingPipeGate, RotatingBarrier
from src.config import (
    DEFAULT_OBSTACLE_SPACING,
    DEFAULT_GAP_SIZE,
    DEFAULT_OBSTACLE_WIDTH,
    INITIAL_OBSTACLE_OFFSET,
    CEILING_Y,
    FLOOR_Y,
)


class Difficulty(str, Enum):
    EASY = "EASY"
    NORMAL = "NORMAL"
    HARD = "HARD"
    INSANE = "INSANE"
    ADAPTIVE = "ADAPTIVE"
    CURRICULUM = "CURRICULUM"


class TrackGenerator:
    """Procedural track generator with automated curriculum progression."""

    def __init__(
        self,
        seed: Optional[int] = 42,
        difficulty: Difficulty = Difficulty.CURRICULUM,
        spacing: float = DEFAULT_OBSTACLE_SPACING,
    ) -> None:
        self.seed: int = seed if seed is not None else random.randint(1, 999999)
        self.difficulty: Difficulty = difficulty
        self.spacing: float = spacing
        self.rng = random.Random(self.seed)
        self.current_generation: int = 1

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(self.seed)

    def get_curriculum_stage(self) -> Tuple[int, str]:
        """Determine curriculum stage based on current generation."""
        gen = self.current_generation
        if gen <= 4:
            return (1, "STAGE 1: FLIGHT FOUNDATIONS (WIDE GAPS)")
        elif gen <= 12:
            return (2, "STAGE 2: PRECISION GATES (STANDARD GAPS)")
        elif gen <= 24:
            return (3, "STAGE 3: DYNAMIC MOVING HAZARDS")
        else:
            return (4, "STAGE 4: ROTATING PADDLES & SLALOM")

    def get_difficulty_params(self, index: int) -> dict:
        """Calculate obstacle parameters based on curriculum and difficulty."""
        progress = min(1.0, index / 30.0)

        if self.difficulty == Difficulty.CURRICULUM:
            stage, _ = self.get_curriculum_stage()
            if stage == 1:
                gap_size = 240.0 - (progress * 15.0)
                allow_moving = False
                allow_rotating = False
            elif stage == 2:
                gap_size = 200.0 - (progress * 20.0)
                allow_moving = False
                allow_rotating = False
            elif stage == 3:
                gap_size = 185.0 - (progress * 25.0)
                allow_moving = index > 3 and self.rng.random() < 0.35
                allow_rotating = False
            else:  # Stage 4
                gap_size = 170.0 - (progress * 30.0)
                allow_moving = index > 3 and self.rng.random() < 0.45
                allow_rotating = index > 6 and self.rng.random() < 0.30

        elif self.difficulty == Difficulty.EASY:
            gap_size = DEFAULT_GAP_SIZE + 30.0 - (progress * 15.0)
            allow_moving = False
            allow_rotating = False
        elif self.difficulty == Difficulty.NORMAL:
            gap_size = DEFAULT_GAP_SIZE - (progress * 20.0)
            allow_moving = index > 4 and self.rng.random() < 0.25
            allow_rotating = index > 8 and self.rng.random() < 0.15
        elif self.difficulty == Difficulty.HARD:
            gap_size = DEFAULT_GAP_SIZE - 30.0 - (progress * 30.0)
            allow_moving = index > 2 and self.rng.random() < 0.45
            allow_rotating = index > 4 and self.rng.random() < 0.35
        elif self.difficulty == Difficulty.INSANE:
            gap_size = DEFAULT_GAP_SIZE - 50.0 - (progress * 20.0)
            allow_moving = index > 1 and self.rng.random() < 0.60
            allow_rotating = index > 3 and self.rng.random() < 0.50
        else:  # Adaptive
            gap_size = DEFAULT_GAP_SIZE - (progress * 20.0)
            allow_moving = index > 6 and self.rng.random() < 0.30
            allow_rotating = index > 10 and self.rng.random() < 0.20

        return {
            "gap_size": max(135.0, gap_size),
            "allow_moving": allow_moving,
            "allow_rotating": allow_rotating,
        }

    def generate_track(self, count: int = 150) -> List[BaseObstacle]:
        """Generate a reproducible obstacle course track."""
        self.rng = random.Random(self.seed)
        obstacles: List[BaseObstacle] = []

        min_gap_y = CEILING_Y + 110.0
        max_gap_y = FLOOR_Y - 110.0

        current_x = INITIAL_OBSTACLE_OFFSET
        prev_gap_y = (min_gap_y + max_gap_y) * 0.5

        for i in range(count):
            params = self.get_difficulty_params(i)
            gap_size = params["gap_size"]

            max_delta = 150.0
            target_gap_y = prev_gap_y + self.rng.uniform(-max_delta, max_delta)
            target_gap_y = max(min_gap_y, min(max_gap_y, target_gap_y))
            prev_gap_y = target_gap_y

            if params["allow_rotating"] and i > 5 and self.rng.random() < 0.3:
                obs = RotatingBarrier(
                    x=current_x + DEFAULT_OBSTACLE_WIDTH * 0.5,
                    center_y=target_gap_y,
                    length=gap_size * 0.85,
                    rotation_speed=self.rng.choice([-1.8, 1.8, -2.5, 2.5]),
                )
            elif params["allow_moving"] and i > 3 and self.rng.random() < 0.5:
                obs = MovingPipeGate(
                    x=current_x,
                    base_gap_y=target_gap_y,
                    gap_size=gap_size,
                    width=DEFAULT_OBSTACLE_WIDTH,
                    amplitude=self.rng.uniform(40.0, 75.0),
                    frequency=self.rng.uniform(0.8, 1.4),
                    phase=self.rng.uniform(0, 3.14),
                )
            else:
                obs = PipeGate(
                    x=current_x,
                    gap_y=target_gap_y,
                    gap_size=gap_size,
                    width=DEFAULT_OBSTACLE_WIDTH,
                )

            obstacles.append(obs)
            current_x += self.spacing

        return obstacles
