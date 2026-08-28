"""
Simulation Telemetry and Metrics Tracker.
"""

from __future__ import annotations
import csv
import json
import os
from typing import List, Dict, Any


class MetricsTracker:
    """Stores and exports simulation run statistics."""

    def __init__(self) -> None:
        self.generation_logs: List[Dict[str, Any]] = []

    def log_generation(self, stats: Dict[str, Any]) -> None:
        self.generation_logs.append(stats)

    def export_csv(self, filepath: str) -> None:
        """Export logged generation metrics to CSV."""
        if not self.generation_logs:
            return
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        keys = self.generation_logs[0].keys()
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(self.generation_logs)
