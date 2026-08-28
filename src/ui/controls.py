"""
Interactive UI Controls, Buttons, Sliders, and Command Deck.
"""

from __future__ import annotations
from typing import Callable, List, Tuple, Optional, Any
import pygame
from src.ui.theme import FontManager, draw_panel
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


class Button:
    """Interactive click button with hover states."""

    def __init__(
        self,
        rect: pygame.Rect,
        text: str,
        callback: Callable[[], Any],
        color: Tuple[int, int, int] = COLOR_CYAN_PRIMARY,
        shortcut: Optional[str] = None,
    ) -> None:
        self.rect = rect
        self.text = text
        self.callback = callback
        self.color = color
        self.shortcut = shortcut
        self.is_hovered: bool = False
        self.fm = FontManager.get()

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.callback()
                return True
        return False

    def draw(self, surface: pygame.Surface) -> None:
        bg_color = (self.color[0] // 3, self.color[1] // 3, self.color[2] // 3) if self.is_hovered else (20, 26, 40)
        border_col = self.color if self.is_hovered else (self.color[0] // 2, self.color[1] // 2, self.color[2] // 2)
        pygame.draw.rect(surface, bg_color, self.rect, border_radius=5)
        pygame.draw.rect(surface, border_col, self.rect, width=1, border_radius=5)

        txt = f"{self.text} [{self.shortcut}]" if self.shortcut else self.text
        txt_surf = self.fm.font_small.render(txt, True, COLOR_TEXT_WHITE if self.is_hovered else self.color)
        tx = self.rect.x + (self.rect.width - txt_surf.get_width()) // 2
        ty = self.rect.y + (self.rect.height - txt_surf.get_height()) // 2
        surface.blit(txt_surf, (tx, ty))


class Slider:
    """Draggable numeric parameter slider."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        min_val: float,
        max_val: float,
        initial_val: float,
        on_change: Callable[[float], None],
        val_format: str = "{:.2f}",
    ) -> None:
        self.rect = rect
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.on_change = on_change
        self.val_format = val_format
        self.is_dragging: bool = False
        self.fm = FontManager.get()

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.is_dragging = True
                self._update_val_from_mouse(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.is_dragging = False
        elif event.type == pygame.MOUSEMOTION and self.is_dragging:
            self._update_val_from_mouse(event.pos[0])
            return True
        return False

    def _update_val_from_mouse(self, mouse_x: int) -> None:
        fraction = max(0.0, min(1.0, (mouse_x - self.rect.x) / self.rect.width))
        self.value = self.min_val + fraction * (self.max_val - self.min_val)
        self.on_change(self.value)

    def draw(self, surface: pygame.Surface) -> None:
        # Label & value
        txt = f"{self.label}: {self.val_format.format(self.value)}"
        lbl_surf = self.fm.font_small.render(txt, True, COLOR_TEXT_MUTED)
        surface.blit(lbl_surf, (self.rect.x, self.rect.y - 15))

        # Track
        pygame.draw.rect(surface, (28, 36, 54), self.rect, border_radius=3)
        fraction = (self.value - self.min_val) / max(1e-5, (self.max_val - self.min_val))
        fill_w = int(self.rect.width * fraction)
        if fill_w > 0:
            fill_rect = pygame.Rect(self.rect.x, self.rect.y, fill_w, self.rect.height)
            pygame.draw.rect(surface, COLOR_CYAN_PRIMARY, fill_rect, border_radius=3)

        # Handle knob
        knob_x = self.rect.x + fill_w
        knob_y = self.rect.y + self.rect.height // 2
        pygame.draw.circle(surface, COLOR_TEXT_WHITE, (knob_x, knob_y), 6)
