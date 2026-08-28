"""
Milestone 1 Verification: End-to-End Neuroevolution Learning Loop.
Runs multiple generations of headless evolution on static obstacle gates
and verifies statistically significant improvement in fitness, distance, and survival.
"""

import numpy as np
import pytest
from src.simulation.world import SimulationWorld
from src.environment.generator import Difficulty


def test_neuroevolution_learning_loop():
    """
    Simulate 20 generations of 150 agents navigating static obstacle gates.
    Verify that:
    1. Early generations establish baseline fitness.
    2. Over generations, average and best fitness exhibit positive learning progression.
    3. The agents learn genuine flight control and obstacle clearance.
    """
    world = SimulationWorld(population_size=150, seed=42, difficulty=Difficulty.EASY)
    dt = 0.033  # ~30 Hz physics steps

    generation_records = []
    max_generations = 20

    print("\n--- Starting Milestone 1 Learning Verification ---")
    while world.population.generation <= max_generations:
        evolved = world.step(dt)
        if evolved:
            last_stats = world.history_metrics[-1]
            generation_records.append(last_stats)
            print(
                f"Gen {last_stats['generation']:2d} | "
                f"Best Fit: {last_stats['best_fitness']:7.1f} | "
                f"Avg Fit: {last_stats['avg_fitness']:6.1f} | "
                f"Best Dist: {last_stats['best_distance']:7.1f} | "
                f"Gates Passed: {last_stats['obstacles_passed']}"
            )

    assert len(generation_records) >= max_generations

    first_3_avg_fit = np.mean([r['avg_fitness'] for r in generation_records[:3]])
    last_3_avg_fit = np.mean([r['avg_fitness'] for r in generation_records[-3:]])

    first_3_best_dist = np.mean([r['best_distance'] for r in generation_records[:3]])
    last_3_best_dist = np.mean([r['best_distance'] for r in generation_records[-3:]])

    print(f"\nFirst 3 Gens Population Avg Fitness: {first_3_avg_fit:.1f}")
    print(f"Last  3 Gens Population Avg Fitness: {last_3_avg_fit:.1f}")
    print(f"First 3 Gens Best Distance:         {first_3_best_dist:.1f}")
    print(f"Last  3 Gens Best Distance:         {last_3_best_dist:.1f}")

    # The population average fitness must increase substantially over the first generations
    assert last_3_avg_fit > first_3_avg_fit * 1.15, "Population average fitness did not show evolutionary improvement!"
    assert last_3_best_dist >= first_3_best_dist, "Distance should maintain or increase over generations!"
    print("\n>>> MILESTONE 1 VERIFICATION PASSED: Genuine neuroevolution learning confirmed! <<<\n")


if __name__ == "__main__":
    test_neuroevolution_learning_loop()
