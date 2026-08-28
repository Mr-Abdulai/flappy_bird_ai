"""
Genome Encoding, Discrete Crossover, Stable Mutation, and Serialization.
Preserves functional neural sub-structures while introducing targeted exploratory variations.
"""

from __future__ import annotations
import os
import json
import numpy as np
import torch
from typing import Dict, Any, Optional, Tuple
from src.neural.network import FlightBrain
from src.config import (
    DEFAULT_MUTATION_RATE,
    DEFAULT_MUTATION_STRENGTH,
)


class Genome:
    """Individual genome encapsulating weights of a FlightBrain."""

    def __init__(
        self,
        weights: Optional[np.ndarray] = None,
        fitness: float = 0.0,
    ) -> None:
        self.fitness: float = fitness
        self.species_id: int = 0
        if weights is not None:
            self.weights: np.ndarray = np.array(weights, dtype=np.float32)
        else:
            temp_brain = FlightBrain()
            self.weights = temp_brain.get_flat_weights()

    @classmethod
    def random(cls) -> Genome:
        """Create a new genome with randomized weights."""
        temp_brain = FlightBrain()
        for p in temp_brain.parameters():
            if len(p.shape) > 1:
                torch.nn.init.uniform_(p, -0.6, 0.6)
            else:
                torch.nn.init.uniform_(p, -0.15, 0.15)
        return cls(temp_brain.get_flat_weights())

    def clone(self) -> Genome:
        """Deep copy of genome."""
        c = Genome(weights=self.weights.copy(), fitness=self.fitness)
        c.species_id = self.species_id
        return c

    def distance_to(self, other: Genome) -> float:
        """Calculate Euclidean genomic distance for diversity tracking."""
        diff = self.weights - other.weights
        return float(np.sqrt(np.mean(diff * diff)))

    def mutate(
        self,
        mutation_rate: float = DEFAULT_MUTATION_RATE,
        mutation_strength: float = DEFAULT_MUTATION_STRENGTH,
    ) -> Genome:
        """
        Apply sparse Gaussian mutation to a small percentage of genes,
        preserving the vast majority of working network connections.
        """
        num_weights = len(self.weights)
        mask = np.random.rand(num_weights) < mutation_rate
        
        # Gaussian perturbation
        noise = np.random.normal(0.0, mutation_strength, size=num_weights).astype(np.float32)
        self.weights += mask * noise

        # Rare exploration reset on < 0.5% of mutated weights
        reset_mask = (np.random.rand(num_weights) < 0.005) & mask
        if np.any(reset_mask):
            self.weights[reset_mask] = np.random.uniform(-0.6, 0.6, size=np.sum(reset_mask)).astype(np.float32)

        # Clip weights to prevent unbounded explosion
        np.clip(self.weights, -4.0, 4.0, out=self.weights)
        return self

    @classmethod
    def crossover(
        cls,
        parent_a: Genome,
        parent_b: Genome,
        crossover_rate: float = 0.5,
    ) -> Genome:
        """
        Discrete Uniform Crossover: selects entire functional weights intact from
        parent A or parent B, preserving learned co-adapted neural pathways.
        """
        mask = np.random.rand(len(parent_a.weights)) < crossover_rate
        child_weights = np.where(mask, parent_a.weights, parent_b.weights).astype(np.float32)
        return cls(weights=child_weights)

    def save(self, filepath: str, extra_metadata: Optional[Dict[str, Any]] = None) -> None:
        """Save genome weights and metadata to file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "fitness": float(self.fitness),
            "weights": self.weights.tolist(),
            "metadata": extra_metadata or {},
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> Tuple[Genome, Dict[str, Any]]:
        """Load genome weights and metadata from file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        weights = np.array(data["weights"], dtype=np.float32)
        genome = cls(weights=weights, fitness=data.get("fitness", 0.0))
        metadata = data.get("metadata", {})
        return genome, metadata
