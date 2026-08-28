"""
PyTorch Neural Network Architecture for Autonomous Flight.
Provides efficient feed-forward evaluation, batched inference, and activation inspection.
"""

from __future__ import annotations
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import numpy as np
from src.config import (
    NN_INPUT_SIZE,
    NN_HIDDEN_1_SIZE,
    NN_HIDDEN_2_SIZE,
    NN_OUTPUT_SIZE,
)


class FlightBrain(nn.Module):
    """
    Feed-forward neural network for aircraft navigation.
    Topology: 20 -> 32 (Tanh) -> 16 (Tanh) -> 3 (Sigmoid)
    Outputs: [Thrust, Turn Up, Turn Down]
    """

    def __init__(
        self,
        input_size: int = NN_INPUT_SIZE,
        h1_size: int = NN_HIDDEN_1_SIZE,
        h2_size: int = NN_HIDDEN_2_SIZE,
        output_size: int = NN_OUTPUT_SIZE,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.h1_size = h1_size
        self.h2_size = h2_size
        self.output_size = output_size

        self.fc1 = nn.Linear(input_size, h1_size)
        self.fc2 = nn.Linear(h1_size, h2_size)
        self.fc3 = nn.Linear(h2_size, output_size)

        self.act1 = nn.Tanh()
        self.act2 = nn.Tanh()
        self.act_out = nn.Sigmoid()

        # Cache last activations for UI visualizer
        self.last_activations: Dict[str, np.ndarray] = {}

    def forward(
        self,
        x: torch.Tensor,
        record_activations: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass with optional activation caching for live UI rendering.
        """
        h1 = self.act1(self.fc1(x))
        h2 = self.act2(self.fc2(h1))
        out = self.act_out(self.fc3(h2))

        if record_activations:
            self.last_activations = {
                "inputs": x.detach().cpu().numpy().flatten(),
                "hidden1": h1.detach().cpu().numpy().flatten(),
                "hidden2": h2.detach().cpu().numpy().flatten(),
                "outputs": out.detach().cpu().numpy().flatten(),
            }

        return out

    def get_flat_weights(self) -> np.ndarray:
        """Extract all model parameters as a single 1D numpy array."""
        params = []
        for p in self.parameters():
            params.append(p.detach().cpu().numpy().flatten())
        return np.concatenate(params).astype(np.float32)

    def set_flat_weights(self, flat_weights: np.ndarray) -> None:
        """Load flat 1D numpy array back into model parameters."""
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                numel = p.numel()
                chunk = flat_weights[offset : offset + numel]
                p.copy_(torch.from_numpy(chunk.reshape(p.shape)))
                offset += numel


def forward_batch_numpy(
    model: FlightBrain,
    batch_observations: np.ndarray,
) -> np.ndarray:
    """
    Vectorized evaluation of a batch of observations (shape: N x 20).
    Returns numpy array of outputs (shape: N x 3).
    """
    if len(batch_observations) == 0:
        return np.empty((0, NN_OUTPUT_SIZE), dtype=np.float32)

    tensor_in = torch.from_numpy(batch_observations).float()
    with torch.no_grad():
        tensor_out = model(tensor_in)
    return tensor_out.numpy()
