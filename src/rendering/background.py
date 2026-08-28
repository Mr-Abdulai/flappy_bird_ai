"""
Parallax Multi-Layer Scrolling Background and World Environment.
Renders stars, neon grid lines, and glowing boundaries.
"""

from __future__ import annotations
import math
import random
from typing import List, Tuple
import pygame
from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    CEILING_Y,
    FLOOR_Y,
    COLOR_BG_DARK,
    COLOR_BG_GRID,
    COLOR_SURFACE_BORDER,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
)
from src.rendering.camera import Camera


class Background:
    """Parallax scrolling layered background."""

    def __init__(self, width: int = SCREEN_WIDTH, height: int = SCREEN_HEIGHT) -> None:
        self.width = width
        self.height = height

        # Generate deterministic background stars across multiple parallax depths
        random.seed(999)
        self.stars_layer1: List[Tuple[float, float, int]] = [
            (random.uniform(0, width * 3), random.uniform(CEILING_Y + 10, FLOOR_Y - 10), random.randint(1, 2))
            for _ in range(80)
        ]
        self.stars_layer2: List[Tuple[float, float, int]] = [
            (random.uniform(0, width * 3), random.uniform(CEILING_Y + 10, FLOOR_Y - 10), random.randint(2, 3))
            for _ in range(50)
        ]
        random.seed()

    def draw(self, surface: pygame.Surface, camera: Camera) -> None:
        """Render background and world boundaries."""
        # 1. Fill base dark sci-fi background
        surface.fill(COLOR_BG_DARK)

        cam_x = camera.pos.x

        # 2. Draw distant star layers with parallax offsets
        # Layer 1 (slowest, farthest stars)
        for x, y, size in self.stars_layer1:
            screen_x = int((x - cam_x * 0.08) % (self.width + 100)) - 50
            screen_y = int(y)
            pygame.draw.circle(surface, (70, 90, 130), (screen_x, screen_y), size)

        # Layer 2 (medium depth stars)
        for x, y, size in self.stars_layer2:
            screen_x = int((x - cam_x * 0.22) % (self.width + 100)) - 50
            screen_y = int(y)
            pygame.draw.circle(surface, (120, 160, 210), (screen_x, screen_y), size)

        # 3. Draw vertical parallax grid lines
        grid_spacing = 80
        grid_offset = int((cam_x * 0.4) % grid_spacing)
        for gx in range(-grid_offset, self.width + grid_spacing, grid_spacing):
            pygame.draw.line(surface, COLOR_BG_GRID, (gx, int(CEILING_Y)), (gx, int(FLOOR_Y)), 1)

        # 4. Draw World Boundaries (Ceiling and Floor hazard rails)
        # Ceiling zone
        ceil_screen_y = int(CEILING_Y * camera.zoom)
        pygame.draw.rect(surface, (10, 12, 18), (0, 0, self.width, ceil_screen_y))
        pygame.draw.line(surface, COLOR_MAGENTA_ACCENT, (0, ceil_screen_y), (self.width, ceil_screen_y), 3)

        # Floor zone
        floor_screen_y = int(FLOOR_Y * camera.zoom)
        pygame.draw.rect(surface, (10, 12, 18), (0, floor_screen_y, self.width, self.height - floor_screen_y))
        pygame.draw.line(surface, COLOR_CYAN_PRIMARY, (0, floor_screen_y), (self.width, floor_screen_y), 3)

        # Subtle hazard hash marks on floor and ceiling
        hash_spacing = 40
        hash_offset = int(cam_x % hash_spacing)
        for hx in range(-hash_offset, self.width + hash_spacing, hash_spacing):
            # Ceiling marks
            pygame.draw.line(surface, (60, 20, 40), (hx, ceil_screen_y - 12), (hx + 10, ceil_screen_y), 2)
            # Floor marks
            pygame.draw.line(surface, (20, 50, 70), (hx, floor_screen_y), (hx + 10, floor_screen_y + 12), 2)
