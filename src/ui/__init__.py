"""UI, dashboards, telemetry graphs, and controls module."""
from src.ui.theme import FontManager, draw_panel, draw_badge
from src.ui.hud import HUD
from src.ui.graphs import MetricGraph
from src.ui.nn_visualizer import NeuralNetworkVisualizer
from src.ui.death_chart import DeathAnalysisChart
from src.ui.controls import Button, Slider
from src.ui.dialogs import ToastNotification

__all__ = [
    'FontManager',
    'draw_panel',
    'draw_badge',
    'HUD',
    'MetricGraph',
    'NeuralNetworkVisualizer',
    'DeathAnalysisChart',
    'Button',
    'Slider',
    'ToastNotification',
]
