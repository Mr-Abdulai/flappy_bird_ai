"""
Real-time Evolutionary Performance Graphs.
Plots Best Fitness, Average Fitness, and Maximum Distance progression curves across generations.
"""

from __future__ import annotations
from typing import List, Dict, Any
import pygame
from src.ui.theme import FontManager, draw_panel
from src.config import (
    COLOR_SURFACE_BORDER,
    COLOR_CYAN_PRIMARY,
    COLOR_AMBER_WARNING,
    COLOR_GREEN_SUCCESS,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
)


class MetricGraph:
    """Line graph plotting generational fitness and distance history."""

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.fm = FontManager.get()

    def draw(self, surface: pygame.Surface, history: List[Dict[str, Any]]) -> None:
        """Render historical curves."""
        # 1. Panel Background
        draw_panel(surface, self.rect, border_color=COLOR_SURFACE_BORDER, bg_color=(16, 20, 32, 220), border_width=1, border_radius=8)

        # Header Title
        title_surf = self.fm.font_small.render("EVOLUTION PROGRESSION HISTORY", True, COLOR_TEXT_WHITE)
        surface.blit(title_surf, (self.rect.x + 12, self.rect.y + 8))

        # Legend
        lx = self.rect.x + self.rect.width - 230
        pygame.draw.circle(surface, COLOR_CYAN_PRIMARY, (lx, self.rect.y + 14), 4)
        surface.blit(self.fm.font_small.render("Best Fit", True, COLOR_TEXT_MUTED), (lx + 8, self.rect.y + 8))
        lx += 75
        pygame.draw.circle(surface, COLOR_AMBER_WARNING, (lx, self.rect.y + 14), 4)
        surface.blit(self.fm.font_small.render("Avg Fit", True, COLOR_TEXT_MUTED), (lx + 8, self.rect.y + 8))
        lx += 75
        pygame.draw.circle(surface, COLOR_GREEN_SUCCESS, (lx, self.rect.y + 14), 4)
        surface.blit(self.fm.font_small.render("Dist (k)", True, COLOR_TEXT_MUTED), (lx + 8, self.rect.y + 8))

        if len(history) < 2:
            placeholder = self.fm.font_small.render("Awaiting more generations...", True, COLOR_TEXT_MUTED)
            surface.blit(placeholder, (self.rect.x + 20, self.rect.y + self.rect.height // 2 - 8))
            return

        # Graph plot area
        gx = self.rect.x + 40
        gy = self.rect.y + 32
        gw = self.rect.width - 55
        gh = self.rect.height - 45

        # Subtle grid
        for step in range(1, 4):
            y_line = gy + int(gh * (step / 4.0))
            pygame.draw.line(surface, (26, 34, 52), (gx, y_line), (gx + gw, y_line), 1)

        # Extract values
        best_fits = [h.get("best_fitness", 0.0) for h in history]
        avg_fits = [h.get("avg_fitness", 0.0) for h in history]
        distances = [h.get("best_distance", 0.0) / 10.0 for h in history]  # Scale distance for graph

        max_val = max(100.0, max(best_fits), max(distances))

        # Y-axis labels
        max_lbl = self.fm.font_small.render(f"{int(max_val):,}", True, COLOR_TEXT_MUTED)
        surface.blit(max_lbl, (self.rect.x + 5, gy - 2))

        # Plot curves
        n_pts = len(history)
        step_x = gw / max(1, n_pts - 1)

        def get_coords(data: List[float]) -> List[tuple[int, int]]:
            pts = []
            for idx, val in enumerate(data):
                px = int(gx + idx * step_x)
                py = int(gy + gh - (val / max_val) * gh)
                pts.append((px, py))
            return pts

        pts_best = get_coords(best_fits)
        pts_avg = get_coords(avg_fits)
        pts_dist = get_coords(distances)

        if len(pts_best) >= 2:
            pygame.draw.lines(surface, COLOR_CYAN_PRIMARY, False, pts_best, 2)
            pygame.draw.lines(surface, COLOR_AMBER_WARNING, False, pts_avg, 2)
            pygame.draw.lines(surface, COLOR_GREEN_SUCCESS, False, pts_dist, 1)
