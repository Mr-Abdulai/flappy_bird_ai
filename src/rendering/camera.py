"""
Smooth Dynamic Camera System with Flock, Best-Agent, and Free-Pan Tracking.
Handles viewport transformations, zoom, and lerp damping.
"""

from __future__ import annotations
from enum import Enum
from typing import Tuple, Optional
from src.core.vector import Vec2
from src.config import SCREEN_WIDTH, SCREEN_HEIGHT, WORLD_HEIGHT


class CameraMode(str, Enum):
    FLOCK = "FLOCK"
    BEST_AGENT = "BEST_AGENT"
    FREE_PAN = "FREE_PAN"
    MANUAL_PLAYER = "MANUAL_PLAYER"


class Camera:
    """Dynamic 2D camera with smooth lerp tracking and coordinate transforms."""

    def __init__(self, width: int = SCREEN_WIDTH, height: int = SCREEN_HEIGHT) -> None:
        self.width: int = width
        self.height: int = height
        self.pos: Vec2 = Vec2(0.0, 0.0)
        self.target_pos: Vec2 = Vec2(0.0, 0.0)
        self.mode: CameraMode = CameraMode.FLOCK
        self.lerp_speed: float = 8.0  # Smooth tracking speed
        self.zoom: float = 1.0
        self.offset_x: float = 240.0  # Keep aircraft positioned on left-third of viewport

    def set_mode(self, mode: CameraMode) -> None:
        self.mode = mode

    def world_to_screen(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """Convert world coordinates to screen pixel coordinates."""
        sx = int((world_x - self.pos.x) * self.zoom + self.offset_x)
        sy = int(world_y * self.zoom)
        return (sx, sy)

    def screen_to_world(self, screen_x: int, screen_y: int) -> Tuple[float, float]:
        """Convert screen pixel coordinates to world coordinates."""
        wx = (screen_x - self.offset_x) / self.zoom + self.pos.x
        wy = screen_y / self.zoom
        return (wx, wy)

    def is_visible(self, world_x: float, world_y: float, margin: float = 100.0) -> bool:
        """Check if world coordinate is within the current camera viewport."""
        sx, sy = self.world_to_screen(world_x, world_y)
        return (-margin <= sx <= self.width + margin) and (-margin <= sy <= self.height + margin)

    def update(self, target_x: float, dt: float) -> None:
        """Smoothly update camera position towards target."""
        if self.mode != CameraMode.FREE_PAN:
            self.target_pos.x = target_x

        # Smooth exponential lerp
        factor = 1.0 - (0.5 ** (self.lerp_speed * dt))
        self.pos.x += (self.target_pos.x - self.pos.x) * factor
