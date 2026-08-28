"""
Experiment Runner and Headless Benchmark Suite.
Allows conducting automated hyperparameter comparisons and exporting structured analytics.
"""

from __future__ import annotations
import os
import json
import time
from typing import Dict, Any, List, Optional
import numpy as np
from src.simulation.world import SimulationWorld
from src.environment.generator import Difficulty
from src.config import DEFAULT_POPULATION_SIZE


class ExperimentRunner:
    """Automated headless benchmark runner for comparing evolutionary configurations."""

    @staticmethod
    def run_experiment(
        name: str,
        generations: int = 30,
        population_size: int = DEFAULT_POPULATION_SIZE,
        mutation_rate: float = 0.08,
        mutation_strength: float = 0.20,
        difficulty: Difficulty = Difficulty.NORMAL,
        seed: int = 42,
        log_callback: Optional[callable] = None,
    ) -> Dict[str, Any]:
        """
        Execute a complete headless neuroevolution trial.
        """
        start_time = time.time()
        world = SimulationWorld(population_size=population_size, seed=seed, difficulty=difficulty)
        world.population.mutation_rate = mutation_rate
        world.population.mutation_strength = mutation_strength

        dt = 0.033  # 30 Hz physics
        records: List[Dict[str, Any]] = []

        print(f"\n==========================================")
        print(f"Running Experiment: {name}")
        print(f"Pop: {population_size} | MutRate: {mutation_rate} | MutStr: {mutation_strength} | Diff: {difficulty.value}")
        print(f"==========================================")

        while world.population.generation <= generations:
            evolved = world.step(dt)
            if evolved:
                stats = world.history_metrics[-1]
                records.append(stats)
                msg = (
                    f"[{name}] Gen {stats['generation']:2d}/{generations} | "
                    f"Best Fit: {stats['best_fitness']:7.1f} | "
                    f"Avg Fit: {stats['avg_fitness']:6.1f} | "
                    f"Dist: {stats['best_distance']:7.1f} | "
                    f"Gates: {stats['obstacles_passed']}"
                )
                print(msg)
                if log_callback:
                    log_callback(msg)

        elapsed = time.time() - start_time

        result = {
            "experiment_name": name,
            "population_size": population_size,
            "mutation_rate": mutation_rate,
            "mutation_strength": mutation_strength,
            "difficulty": difficulty.value,
            "seed": seed,
            "generations_completed": len(records),
            "final_best_fitness": records[-1]["best_fitness"] if records else 0.0,
            "final_avg_fitness": records[-1]["avg_fitness"] if records else 0.0,
            "final_max_distance": records[-1]["best_distance"] if records else 0.0,
            "final_gates_passed": records[-1]["obstacles_passed"] if records else 0,
            "all_time_best_fitness": world.population.all_time_best_fitness,
            "elapsed_seconds": round(elapsed, 2),
            "history": records,
        }

        # Save result JSON
        os.makedirs("experiments", exist_ok=True)
        filepath = os.path.join("experiments", f"{name.lower().replace(' ', '_')}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(f"\nCompleted {name} in {elapsed:.1f}s. Saved -> {filepath}\n")
        return result

    @classmethod
    def compare_hyperparameters(cls, generations: int = 25) -> Dict[str, Any]:
        """
        Run a multi-trial benchmark comparing different mutation configurations.
        """
        results = {}
        trials = [
            ("Standard (Rate 0.08, Str 0.20)", 0.08, 0.20),
            ("High Mutation (Rate 0.15, Str 0.35)", 0.15, 0.35),
            ("Low Mutation (Rate 0.03, Str 0.10)", 0.03, 0.10),
        ]

        for name, rate, strength in trials:
            res = cls.run_experiment(
                name=name,
                generations=generations,
                population_size=150,
                mutation_rate=rate,
                mutation_strength=strength,
                difficulty=Difficulty.NORMAL,
                seed=42,
            )
            results[name] = res

        return results
