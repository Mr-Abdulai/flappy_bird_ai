"""
Telemetry HUD, Status Counters, Curriculum Stages, and Real-time Simulation Statistics.
"""

from __future__ import annotations
import pygame
from typing import Dict, Any, TYPE_CHECKING
from src.config import (
    SCREEN_WIDTH,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
    COLOR_AMBER_WARNING,
    COLOR_GREEN_SUCCESS,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
    COLOR_SURFACE,
    COLOR_SURFACE_BORDER,
)
from src.ui.theme import FontManager, draw_panel, draw_badge

if TYPE_CHECKING:
    from src.simulation.world import SimulationWorld
    from src.rendering.camera import Camera


class HUD:
    """Real-time heads-up display overlay for the simulation."""

    def __init__(self) -> None:
        self.fm = FontManager.get()

    def draw(
        self,
        surface: pygame.Surface,
        world: SimulationWorld,
        camera: Camera,
        fps: float,
        speed_mult: int,
        active_mode_name: str = "EVOLUTION",
    ) -> None:
        """Render HUD metrics, curriculum stage, and top information bar."""
        # 1. Top HUD Bar
        bar_height = 42
        bar_rect = pygame.Rect(0, 0, SCREEN_WIDTH, bar_height)
        draw_panel(surface, bar_rect, border_color=COLOR_SURFACE_BORDER, bg_color=(12, 15, 24), border_width=1, border_radius=0)

        # Mode Badge & Title
        x = 12
        x += draw_badge(surface, active_mode_name, x, 10, COLOR_MAGENTA_ACCENT) + 10

        # Generation Counter
        gen_text = f"GEN {world.population.generation}"
        gen_surf = self.fm.font_title.render(gen_text, True, COLOR_TEXT_WHITE)
        surface.blit(gen_surf, (x, 8))
        x += gen_surf.get_width() + 14

        # Alive Counter & Progress
        alive = world.population.alive_count
        total = world.population.size
        alive_color = COLOR_GREEN_SUCCESS if alive > (total * 0.3) else COLOR_AMBER_WARNING
        alive_text = f"ALIVE: {alive}/{total}"
        alive_surf = self.fm.font_bold.render(alive_text, True, alive_color)
        surface.blit(alive_surf, (x, 12))
        x += alive_surf.get_width() + 16

        # Best Fitness (Current & All Time)
        best_fit = world.population.best_fitness
        all_time_fit = world.population.all_time_best_fitness
        fit_text = f"BEST FIT: {best_fit:,.0f} (MAX {all_time_fit:,.0f})"
        fit_surf = self.fm.font_main.render(fit_text, True, COLOR_CYAN_PRIMARY)
        surface.blit(fit_surf, (x, 12))
        x += fit_surf.get_width() + 16

        # Gates Passed
        leader = world.population.get_leader()
        gates_text = f"GATES: {leader.physics.obstacles_passed}"
        gates_surf = self.fm.font_main.render(gates_text, True, COLOR_TEXT_WHITE)
        surface.blit(gates_surf, (x, 12))
        x += gates_surf.get_width() + 16

        # Species & Thermal Burst Status
        num_species = getattr(world.population, 'num_species', 1)
        species_text = f"SPECIES: {num_species}"
        species_surf = self.fm.font_small.render(species_text, True, COLOR_TEXT_MUTED)
        surface.blit(species_surf, (x, 14))
        x += species_surf.get_width() + 10

        if getattr(world.population, 'is_thermal_burst', False):
            x += draw_badge(surface, "BURST EXPLORATION", x, 10, COLOR_AMBER_WARNING) + 10

        # Right-aligned badges: Curriculum Stage, Speed, Camera Mode, FPS
        rx = SCREEN_WIDTH - 12

        # FPS
        fps_text = f"{int(fps)} FPS"
        fps_surf = self.fm.font_small.render(fps_text, True, COLOR_TEXT_MUTED)
        rx -= fps_surf.get_width()
        surface.blit(fps_surf, (rx, 14))
        rx -= 10

        # Speed Multiplier Badge
        speed_color = COLOR_GREEN_SUCCESS if speed_mult == 1 else COLOR_AMBER_WARNING
        speed_badge_w = draw_badge(surface, f"{speed_mult}x SPEED", rx - 75, 10, speed_color)
        rx -= (speed_badge_w + 8)

        # Camera Mode Badge
        cam_badge_w = draw_badge(surface, camera.mode.value, rx - 95, 10, COLOR_CYAN_PRIMARY)
        rx -= (cam_badge_w + 8)

        # Curriculum / Difficulty Stage Badge
        stage_num, stage_name = getattr(world.generator, 'get_curriculum_stage', lambda: (1, world.difficulty.value))()
        diff_text = f"CURRICULUM S{stage_num}" if world.difficulty.value == "CURRICULUM" else world.difficulty.value
        draw_badge(surface, diff_text, rx - 105, 10, (180, 110, 255))
