"""
Unit tests for 20-dimensional raycast sensors, BLX-alpha crossover, and neural inference.
"""

import numpy as np
import pytest
from src.core.vector import Vec2
from src.physics.rigid_body import AircraftPhysics
from src.sensors.raycast import SensorArray
from src.environment.obstacle import PipeGate
from src.neural.network import FlightBrain
from src.neural.genome import Genome
from src.config import NN_INPUT_SIZE


def test_sensor_observation_shape_and_bounds():
    agent = AircraftPhysics(x=100.0, y=360.0)
    sensors = SensorArray()
    obstacles = [PipeGate(x=300.0, gap_y=360.0, gap_size=180.0)]

    obs = sensors.get_observation(agent, obstacles, record_rays=True)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (NN_INPUT_SIZE,)
    assert np.all(obs >= -2.0)
    assert np.all(obs <= 2.0)
    assert len(sensors.last_rays) == 7


def test_neural_forward_pass_and_weights():
    brain = FlightBrain()
    flat_w = brain.get_flat_weights()
    assert flat_w.ndim == 1
    assert len(flat_w) == 1251

    new_w = flat_w + 0.1
    brain.set_flat_weights(new_w)
    reloaded_w = brain.get_flat_weights()
    assert np.allclose(new_w, reloaded_w)


def test_genome_crossover_and_mutation():
    g1 = Genome.random()
    g2 = Genome.random()

    child = Genome.crossover(g1, g2, crossover_rate=0.5)
    assert len(child.weights) == len(g1.weights)

    orig_weights = child.weights.copy()
    child.mutate(mutation_rate=1.0, mutation_strength=0.5)
    assert not np.array_equal(child.weights, orig_weights)

