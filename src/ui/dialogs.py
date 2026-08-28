"""
UI Toast Notifications and Modal Dialogs.
"""

from __future__ import annotations
import pygame
from typing import Optional
from src.ui.theme import FontManager, draw_panel
from src.config import (
    COLOR_CYAN_PRIMARY,
    COLOR_GREEN_SUCCESS,
    COLOR_AMBER_WARNING,
    COLOR_TEXT_WHITE,
)


class ToastNotification:
    """Fading status toast notification shown on screen."""

    def __init__(self) -> None:
        self.message: Optional[str] = None
        self.timer: float = 0.0
        self.duration: float = 3.0
        self.color = COLOR_GREEN_SUCCESS
        self.fm = FontManager.get()

    def show(self, message: str, duration: float = 3.0, color=COLOR_GREEN_SUCCESS) -> None:
        self.message = message
        self.duration = duration
        self.timer = duration
        self.color = color

    def update(self, dt: float) -> None:
        if self.timer > 0.0:
            self.timer -= dt
            if self.timer <= 0.0:
                self.message = None

    def draw(self, surface: pygame.Surface) -> None:
        if not self.message or self.timer <= 0.0:
            return

        txt_surf = self.fm.font_bold.render(self.message, True, COLOR_TEXT_WHITE)
        w = txt_surf.get_width() + 32
        h = 36
        x = (surface.get_width() - w) // 2
        y = 52

        panel_rect = pygame.Rect(x, y, w, h)
        draw_panel(surface, panel_rect, border_color=self.color, bg_color=(16, 22, 36), border_width=2, border_radius=6)
        surface.blit(txt_surf, (x + 16, y + 8))
