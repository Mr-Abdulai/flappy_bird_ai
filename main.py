"""
Main Entry Point for Autonomous Neural Network Flight Simulation.
Supports Interactive Graphical GUI, Headless Benchmarking, and Hyperparameter Experiments.
"""

import argparse
import sys
from src.config import DEFAULT_POPULATION_SIZE
from src.environment.generator import Difficulty
from src.game.app import Application
from src.analytics.experiment import ExperimentRunner


def parse_args():
    parser = argparse.ArgumentParser(
        description="Autonomous Neural Network Flight Simulation & Neuroevolution Game"
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=DEFAULT_POPULATION_SIZE,
        help=f"Population size of agents per generation (default from config: {DEFAULT_POPULATION_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for procedural obstacle course generation (default: 42)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["EASY", "NORMAL", "HARD", "INSANE", "ADAPTIVE", "CURRICULUM"],
        default="NORMAL",
        help="Obstacle course difficulty preset (default: NORMAL)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI display for high-speed training and benchmarking",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=30,
        help="Number of generations to run in headless or experiment mode (default: 30)",
    )
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Run automated multi-trial hyperparameter comparison benchmark",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    difficulty = Difficulty[args.difficulty.upper()]

    if args.experiment:
        print("Starting Hyperparameter Benchmark Suite...")
        results = ExperimentRunner.compare_hyperparameters(generations=args.generations)
        print("\nBenchmark Suite Finished. Results stored in experiments/ directory.")
        sys.exit(0)

    if args.headless:
        print(f"Starting Headless Run ({args.generations} generations, Pop: {args.pop_size}, Difficulty: {difficulty.value})...")
        ExperimentRunner.run_experiment(
            name="Headless_Benchmark",
            generations=args.generations,
            population_size=args.pop_size,
            difficulty=difficulty,
            seed=args.seed,
        )
        sys.exit(0)

    # Graphical interactive GUI mode
    app = Application(
        population_size=args.pop_size,
        seed=args.seed,
        difficulty=difficulty,
        headless=False,
    )
    app.run()


if __name__ == "__main__":
    main()
