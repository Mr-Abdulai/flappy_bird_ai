"""
UI Theme, Font Management, and Styled Widget Primitives.
"""

from __future__ import annotations
import pygame
from typing import Tuple, Optional
from src.config import (
    COLOR_SURFACE,
    COLOR_SURFACE_BORDER,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
    COLOR_AMBER_WARNING,
    COLOR_GREEN_SUCCESS,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
)


class FontManager:
    """Singleton font loader with fallbacks."""
    _instance: Optional[FontManager] = None

    def __init__(self) -> None:
        pygame.font.init()
        font_names = ["segoeui", "helvetica", "arial", "dejavusans"]
        self.font_title = pygame.font.SysFont(font_names, 22, bold=True)
        self.font_main = pygame.font.SysFont(font_names, 15, bold=False)
        self.font_bold = pygame.font.SysFont(font_names, 15, bold=True)
        self.font_small = pygame.font.SysFont(font_names, 12, bold=False)
        self.font_mono = pygame.font.SysFont(["consolas", "couriernew", "monospace"], 13, bold=True)

    @classmethod
    def get(cls) -> FontManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    border_color: Tuple[int, ...] = COLOR_SURFACE_BORDER,
    bg_color: Tuple[int, ...] = COLOR_SURFACE,
    border_width: int = 1,
    border_radius: int = 6,
) -> None:
    """Draw modern rounded dashboard panel with alpha transparency support."""
    if len(bg_color) == 4 and bg_color[3] < 255:
        panel_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pygame.draw.rect(panel_surf, bg_color, (0, 0, rect.width, rect.height), border_radius=border_radius)
        if border_width > 0:
            border_c = border_color if len(border_color) == 4 else (border_color[0], border_color[1], border_color[2], 220)
            pygame.draw.rect(panel_surf, border_c, (0, 0, rect.width, rect.height), width=border_width, border_radius=border_radius)
        surface.blit(panel_surf, (rect.x, rect.y))
    else:
        pygame.draw.rect(surface, bg_color, rect, border_radius=border_radius)
        if border_width > 0:
            pygame.draw.rect(surface, border_color, rect, width=border_width, border_radius=border_radius)


def draw_badge(
    surface: pygame.Surface,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int] = COLOR_CYAN_PRIMARY,
) -> int:
    """Draw a small glowing badge with text. Returns badge width."""
    fm = FontManager.get()
    txt_surf = fm.font_small.render(text, True, color)
    w = txt_surf.get_width() + 14
    h = 20
    badge_rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surface, (color[0] // 5, color[1] // 5, color[2] // 5), badge_rect, border_radius=4)
    pygame.draw.rect(surface, color, badge_rect, width=1, border_radius=4)
    surface.blit(txt_surf, (x + 7, y + 2))
    return w
