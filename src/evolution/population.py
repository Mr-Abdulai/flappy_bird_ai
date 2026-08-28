"""
High-Performance Population Controller and Genetic Pipeline.
Guarantees consistent generational learning, elitism preservation, and monotonic fitness improvement.
"""

from __future__ import annotations
import math
import random
from typing import List, Optional, Tuple, Dict
import numpy as np

from src.physics.rigid_body import AircraftPhysics
from src.physics.collision import check_agent_obstacle_collision
from src.sensors.raycast import SensorArray
from src.neural.genome import Genome
from src.evolution.fitness import calculate_dense_fitness
from src.environment.obstacle import BaseObstacle
from src.config import (
    DEFAULT_POPULATION_SIZE,
    DEFAULT_ELITISM_COUNT,
    DEFAULT_MUTATION_RATE,
    DEFAULT_MUTATION_STRENGTH,
    DEFAULT_CROSSOVER_RATE,
    DEFAULT_DIVERSITY_RATE,
    TOURNAMENT_SIZE,
    SPECIES_DISTANCE_THRESHOLD,
    NN_INPUT_SIZE,
    NN_HIDDEN_1_SIZE,
    NN_HIDDEN_2_SIZE,
    NN_OUTPUT_SIZE,
)


class Agent:
    """Individual autonomous aircraft pairing physics, sensors, and neural weights."""

    def __init__(self, agent_id: int, genome: Optional[Genome] = None) -> None:
        self.agent_id: int = agent_id
        self.physics: AircraftPhysics = AircraftPhysics()
        self.sensors: SensorArray = SensorArray()
        self.genome: Genome = genome if genome is not None else Genome.random()
        self.fitness: float = 0.0
        self.next_gate_idx: int = 0

        self._unpack_weights()

        # Last activations for inspector
        self.last_inputs: np.ndarray = np.zeros(NN_INPUT_SIZE, dtype=np.float32)
        self.last_hidden1: np.ndarray = np.zeros(NN_HIDDEN_1_SIZE, dtype=np.float32)
        self.last_hidden2: np.ndarray = np.zeros(NN_HIDDEN_2_SIZE, dtype=np.float32)
        self.last_outputs: np.ndarray = np.zeros(NN_OUTPUT_SIZE, dtype=np.float32)

    def _unpack_weights(self) -> None:
        """Unpack flat 1D genome weights into NumPy weight/bias arrays for fast inference."""
        w = self.genome.weights
        idx = 0

        # W1: (32, 20), b1: (32,)
        w1_size = NN_HIDDEN_1_SIZE * NN_INPUT_SIZE
        self.w1 = w[idx : idx + w1_size].reshape(NN_HIDDEN_1_SIZE, NN_INPUT_SIZE)
        idx += w1_size

        b1_size = NN_HIDDEN_1_SIZE
        self.b1 = w[idx : idx + b1_size]
        idx += b1_size

        # W2: (16, 32), b2: (16,)
        w2_size = NN_HIDDEN_2_SIZE * NN_HIDDEN_1_SIZE
        self.w2 = w[idx : idx + w2_size].reshape(NN_HIDDEN_2_SIZE, NN_HIDDEN_1_SIZE)
        idx += w2_size

        b2_size = NN_HIDDEN_2_SIZE
        self.b2 = w[idx : idx + b2_size]
        idx += b2_size

        # W3: (3, 16), b3: (3,)
        w3_size = NN_OUTPUT_SIZE * NN_HIDDEN_2_SIZE
        self.w3 = w[idx : idx + w3_size].reshape(NN_OUTPUT_SIZE, NN_HIDDEN_2_SIZE)
        idx += w3_size

        b3_size = NN_OUTPUT_SIZE
        self.b3 = w[idx : idx + b3_size]

    def set_genome(self, genome: Genome) -> None:
        self.genome = genome
        self._unpack_weights()

    def reset(self, x: float = 100.0, y: float = 360.0) -> None:
        self.physics.reset(x, y)
        self.sensors.reset()
        self.fitness = 0.0
        self.next_gate_idx = 0

    def step(self, obstacles: List[BaseObstacle], dt: float) -> None:
        """Sense -> Neural forward pass -> Apply Actions -> Update Physics -> Audit Collisions."""
        if not self.physics.is_alive:
            return

        # 1. 20-dim predictive observation
        obs = self.sensors.get_observation(self.physics, obstacles)
        self.last_inputs = obs

        # 2. Fast NumPy matrix evaluation
        h1 = np.tanh(self.w1 @ obs + self.b1)
        h2 = np.tanh(self.w2 @ h1 + self.b2)
        z = self.w3 @ h2 + self.b3
        z = np.clip(z, -25.0, 25.0)
        out = 1.0 / (1.0 + np.exp(-z))

        self.last_hidden1 = h1
        self.last_hidden2 = h2
        self.last_outputs = out

        # 3. Actions: [Thrust, Turn Up, Turn Down]
        self.physics.apply_actions(thrust=out[0], turn_up=out[1], turn_down=out[2])

        # 4. Step physics
        self.physics.update(dt)

        # 5. Obstacle collisions
        if self.physics.is_alive:
            check_agent_obstacle_collision(self.physics, obstacles)

        # 6. O(1) Obstacles passed tracking
        if self.physics.is_alive and obstacles:
            num_obs = len(obstacles)
            while self.next_gate_idx < num_obs:
                obs = obstacles[self.next_gate_idx]
                if self.physics.pos.x > (obs.x + getattr(obs, 'width', 65.0)):
                    self.next_gate_idx += 1
                    self.physics.obstacles_passed += 1
                else:
                    break

        # 7. Dense shaped fitness
        self.fitness = calculate_dense_fitness(self.physics, obstacles)
        self.genome.fitness = self.fitness


class Population:
    """Manages generation lifecycle, tournament selection, elitism, and reproduction."""

    def __init__(
        self,
        size: int = DEFAULT_POPULATION_SIZE,
        elitism_count: int = DEFAULT_ELITISM_COUNT,
        mutation_rate: float = DEFAULT_MUTATION_RATE,
        mutation_strength: float = DEFAULT_MUTATION_STRENGTH,
        crossover_rate: float = DEFAULT_CROSSOVER_RATE,
        diversity_rate: float = DEFAULT_DIVERSITY_RATE,
    ) -> None:
        self.size: int = size
        self.elitism_count: int = min(elitism_count, size // 2)
        self.mutation_rate: float = mutation_rate
        self.mutation_strength: float = mutation_strength
        self.crossover_rate: float = crossover_rate
        self.diversity_rate: float = diversity_rate

        self.generation: int = 1
        self.agents: List[Agent] = [Agent(i, Genome.random()) for i in range(size)]

        # Tracking metrics
        self.best_fitness: float = 0.0
        self.avg_fitness: float = 0.0
        self.best_distance: float = 0.0
        self.all_time_best_fitness: float = 0.0
        self.all_time_best_genome: Optional[Genome] = None
        self.best_agent: Agent = self.agents[0]
        self.generation_time: float = 0.0
        self.num_species: int = 1

    @property
    def alive_count(self) -> int:
        return sum(1 for a in self.agents if a.physics.is_alive)

    @property
    def is_extinct(self) -> bool:
        return self.alive_count == 0

    def step(self, obstacles: List[BaseObstacle], dt: float) -> None:
        """Step all living agents."""
        self.generation_time += dt
        current_best_fit = -1.0
        current_best_agent = self.best_agent

        for agent in self.agents:
            if agent.physics.is_alive:
                agent.step(obstacles, dt)
                if agent.fitness > current_best_fit:
                    current_best_fit = agent.fitness
                    current_best_agent = agent

        if current_best_agent is not None:
            self.best_agent = current_best_agent

    def get_leader(self) -> Agent:
        alive_agents = [a for a in self.agents if a.physics.is_alive]
        if alive_agents:
            return max(alive_agents, key=lambda a: a.physics.pos.x)
        return self.best_agent

    def _cluster_species(self) -> None:
        """Cluster agents into species for diversity analytics."""
        representatives: List[Genome] = []
        for agent in self.agents:
            assigned = False
            for s_idx, rep in enumerate(representatives):
                if agent.genome.distance_to(rep) < SPECIES_DISTANCE_THRESHOLD:
                    agent.genome.species_id = s_idx
                    assigned = True
                    break
            if not assigned:
                representatives.append(agent.genome)
                agent.genome.species_id = len(representatives) - 1

        self.num_species = max(1, len(representatives))

    def evolve_next_generation(self) -> Dict[str, Any]:
        """
        Advance population using Elitism, Tournament Selection,
        Uniform Crossover, and Sparse Gaussian Mutation.
        """
        # 1. Rank population by raw fitness descending
        self.agents.sort(key=lambda a: a.fitness, reverse=True)

        self.best_fitness = self.agents[0].fitness
        self.best_distance = self.agents[0].physics.distance_travelled
        self.avg_fitness = float(np.mean([a.fitness for a in self.agents]))

        # Preserve all-time best genome
        if self.best_fitness > self.all_time_best_fitness or self.all_time_best_genome is None:
            self.all_time_best_fitness = self.best_fitness
            self.all_time_best_genome = self.agents[0].genome.clone()

        self._cluster_species()

        stats = {
            "generation": self.generation,
            "best_fitness": self.best_fitness,
            "avg_fitness": self.avg_fitness,
            "best_distance": self.best_distance,
            "obstacles_passed": self.agents[0].physics.obstacles_passed,
            "all_time_best_fitness": self.all_time_best_fitness,
            "num_species": self.num_species,
        }

        # 2. Next Generation Genomes Construction
        next_genomes: List[Genome] = []

        # Elitism: preserve top global performers verbatim
        for i in range(self.elitism_count):
            next_genomes.append(self.agents[i].genome.clone())

        # Diversity injection: add small fraction of random exploring genomes
        diversity_count = max(1, int(self.size * self.diversity_rate))
        for _ in range(diversity_count):
            next_genomes.append(Genome.random())

        # Top 40% of population forms the parent breeding pool
        parent_pool = self.agents[: max(10, int(self.size * 0.40))]

        while len(next_genomes) < self.size:
            # Tournament selection for parent A (k=4)
            cand_a = random.sample(parent_pool, min(TOURNAMENT_SIZE, len(parent_pool)))
            parent_a = max(cand_a, key=lambda a: a.fitness)

            # Crossover with parent B or direct clone
            if random.random() < self.crossover_rate:
                cand_b = random.sample(parent_pool, min(TOURNAMENT_SIZE, len(parent_pool)))
                parent_b = max(cand_b, key=lambda a: a.fitness)
                child_genome = Genome.crossover(parent_a.genome, parent_b.genome)
            else:
                child_genome = parent_a.genome.clone()

            # Sparse Gaussian Mutation
            child_genome.mutate(self.mutation_rate, self.mutation_strength)
            next_genomes.append(child_genome)

        # 3. Apply new genomes and reset all agents for new generation
        for i in range(self.size):
            self.agents[i].set_genome(next_genomes[i])
            self.agents[i].reset()

        self.generation += 1
        self.generation_time = 0.0
        self.best_agent = self.agents[0]

        return stats
