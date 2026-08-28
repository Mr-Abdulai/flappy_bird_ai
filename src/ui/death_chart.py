"""
Death Reason and Failure Analysis Chart.
Displays breakdown of collision failure causes across generations.
"""

from __future__ import annotations
from typing import Dict
import pygame
from src.ui.theme import FontManager, draw_panel
from src.config import (
    COLOR_SURFACE_BORDER,
    COLOR_MAGENTA_ACCENT,
    COLOR_AMBER_WARNING,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
)


class DeathAnalysisChart:
    """Widget rendering failure cause breakdown."""

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.fm = FontManager.get()

    def draw(self, surface: pygame.Surface, stats: Dict[str, int]) -> None:
        """Render breakdown bar chart of death reasons."""
        draw_panel(surface, self.rect, border_color=COLOR_SURFACE_BORDER, bg_color=(16, 20, 32, 220), border_width=1, border_radius=8)

        # Header
        title_surf = self.fm.font_small.render("FAILURE ANALYSIS / DEATH CAUSES", True, COLOR_TEXT_WHITE)
        surface.blit(title_surf, (self.rect.x + 12, self.rect.y + 8))

        total_deaths = sum(stats.values())
        if total_deaths == 0:
            placeholder = self.fm.font_small.render("No collision data recorded yet.", True, COLOR_TEXT_MUTED)
            surface.blit(placeholder, (self.rect.x + 12, self.rect.y + 35))
            return

        y_offset = self.rect.y + 30
        bar_max_w = self.rect.width - 150

        # Sort death causes by occurrence
        sorted_causes = sorted(stats.items(), key=lambda item: item[1], reverse=True)[:4]

        for cause, count in sorted_causes:
            pct = (count / total_deaths) * 100.0
            bar_w = int(bar_max_w * (count / total_deaths))

            # Friendly formatted name
            clean_name = cause.replace("_COLLISION", "").replace("_", " ").title()[:12]
            name_surf = self.fm.font_small.render(clean_name, True, COLOR_TEXT_MUTED)
            surface.blit(name_surf, (self.rect.x + 12, y_offset))

            # Bar background & fill
            bar_rect = pygame.Rect(self.rect.x + 85, y_offset + 3, bar_max_w, 10)
            pygame.draw.rect(surface, (25, 32, 48), bar_rect, border_radius=3)
            if bar_w > 0:
                fill_rect = pygame.Rect(self.rect.x + 85, y_offset + 3, bar_w, 10)
                pygame.draw.rect(surface, COLOR_MAGENTA_ACCENT, fill_rect, border_radius=3)

            # Percentage text
            pct_surf = self.fm.font_small.render(f"{pct:.0f}%", True, COLOR_TEXT_WHITE)
            surface.blit(pct_surf, (self.rect.x + 95 + bar_max_w, y_offset))

            y_offset += 20
