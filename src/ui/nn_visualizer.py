"""
Live Neural Network Visualizer Panel.
Renders node activations, weights polarity/magnitude, and decision outputs in real time.
"""

from __future__ import annotations
import pygame
import numpy as np
from typing import Tuple, List, Optional
from src.evolution.population import Agent
from src.ui.theme import FontManager, draw_panel
from src.config import (
    COLOR_SURFACE,
    COLOR_SURFACE_BORDER,
    COLOR_CYAN_PRIMARY,
    COLOR_MAGENTA_ACCENT,
    COLOR_GREEN_SUCCESS,
    COLOR_TEXT_WHITE,
    COLOR_TEXT_MUTED,
)


class NeuralNetworkVisualizer:
    """Real-time neural network graph visualizer."""

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.fm = FontManager.get()
        self.input_labels = [
            "R-60", "R-35", "R-15", "R0", "R+15", "R+35", "R+60",
            "dR-60", "dR-35", "dR-15", "dR0", "dR+15", "dR+35", "dR+60",
            "Vy", "Vx", "Sinθ", "GapX", "GapY", "GateVy"
        ]
        self.output_labels = ["THRUST", "PITCH UP", "PITCH DN"]

    def draw(self, surface: pygame.Surface, agent: Optional[Agent]) -> None:
        """Render the neural network architecture, weights, and live activations."""
        if agent is None:
            return

        # 1. Background Panel
        draw_panel(surface, self.rect, border_color=COLOR_SURFACE_BORDER, bg_color=(16, 20, 32, 220), border_width=1, border_radius=8)

        # Panel Header
        species_txt = f" (SPECIES #{getattr(agent.genome, 'species_id', 0)})"
        title = f"BRAIN INSPECTOR — AGENT #{agent.agent_id}{species_txt}"
        title_surf = self.fm.font_small.render(title, True, COLOR_CYAN_PRIMARY)
        surface.blit(title_surf, (self.rect.x + 12, self.rect.y + 8))

        # Node coordinates layout
        inner_x = self.rect.x + 16
        inner_y = self.rect.y + 26
        inner_w = self.rect.width - 32
        inner_h = self.rect.height - 34

        col_x = [
            inner_x + int(inner_w * 0.12),  # Inputs
            inner_x + int(inner_w * 0.40),  # Hidden 1
            inner_x + int(inner_w * 0.68),  # Hidden 2
            inner_x + int(inner_w * 0.90),  # Outputs
        ]

        def get_layer_y_coords(num_nodes: int) -> List[int]:
            spacing = inner_h / (num_nodes + 1)
            return [int(inner_y + spacing * (i + 1)) for i in range(num_nodes)]

        in_y = get_layer_y_coords(20)
        h1_y = get_layer_y_coords(32)
        h2_y = get_layer_y_coords(16)
        out_y = get_layer_y_coords(3)

        # 2. Draw Strongest Weight Connections (subsampled for clean rendering)
        w1 = agent.w1
        for j in range(0, 32, 3):
            for i in range(0, 20, 3):
                weight = w1[j, i]
                if abs(weight) > 0.4:
                    color = (0, 200, 255) if weight > 0 else (255, 60, 100)
                    pygame.draw.line(surface, color, (col_x[0], in_y[i]), (col_x[1], h1_y[j]), 1)

        w2 = agent.w2
        for j in range(0, 16, 2):
            for i in range(0, 32, 4):
                weight = w2[j, i]
                if abs(weight) > 0.4:
                    color = (0, 200, 255) if weight > 0 else (255, 60, 100)
                    pygame.draw.line(surface, color, (col_x[1], h1_y[i]), (col_x[2], h2_y[j]), 1)

        w3 = agent.w3
        for j in range(3):
            for i in range(16):
                weight = w3[j, i]
                if abs(weight) > 0.3:
                    color = (0, 240, 200) if weight > 0 else (255, 60, 120)
                    pygame.draw.line(surface, color, (col_x[2], h2_y[i]), (col_x[3], out_y[j]), 1)

        # 3. Draw Nodes with Live Glow Activations
        # Input Nodes
        inputs = agent.last_inputs
        for i in range(20):
            val = float(inputs[i]) if i < len(inputs) else 0.0
            act = max(0.0, min(1.0, (val + 1.0) * 0.5))
            color = (int(act * 255), int(act * 255), int(act * 255))
            pygame.draw.circle(surface, color, (col_x[0], in_y[i]), 3)
            pygame.draw.circle(surface, COLOR_CYAN_PRIMARY, (col_x[0], in_y[i]), 3, 1)

            if i % 2 == 0 or i >= 14:  # Subsample labels for clean text
                lbl_surf = self.fm.font_small.render(self.input_labels[i], True, COLOR_TEXT_MUTED)
                surface.blit(lbl_surf, (col_x[0] - lbl_surf.get_width() - 5, in_y[i] - 5))

        # Hidden 1 Nodes
        h1 = agent.last_hidden1
        for i in range(32):
            val = float(h1[i]) if i < len(h1) else 0.0
            act = max(0.0, min(1.0, (val + 1.0) * 0.5))
            color = (int(act * 0), int(act * 240), int(act * 255))
            pygame.draw.circle(surface, color, (col_x[1], h1_y[i]), 2)

        # Hidden 2 Nodes
        h2 = agent.last_hidden2
        for i in range(16):
            val = float(h2[i]) if i < len(h2) else 0.0
            act = max(0.0, min(1.0, (val + 1.0) * 0.5))
            color = (int(act * 200), int(act * 100), int(act * 255))
            pygame.draw.circle(surface, color, (col_x[2], h2_y[i]), 3)

        # Output Nodes
        outputs = agent.last_outputs
        for i in range(3):
            val = float(outputs[i]) if i < len(outputs) else 0.0
            act = max(0.0, min(1.0, val))
            color = COLOR_GREEN_SUCCESS if act > 0.5 else (60, 70, 90)
            pygame.draw.circle(surface, color, (col_x[3], out_y[i]), 6)
            pygame.draw.circle(surface, COLOR_TEXT_WHITE, (col_x[3], out_y[i]), 6, 1)

            lbl = f"{self.output_labels[i]} ({val:.2f})"
            lbl_color = COLOR_GREEN_SUCCESS if act > 0.5 else COLOR_TEXT_WHITE
            lbl_surf = self.fm.font_small.render(lbl, True, lbl_color)
            surface.blit(lbl_surf, (col_x[3] + 10, out_y[i] - 7))
