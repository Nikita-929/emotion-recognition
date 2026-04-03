"""
Spiking Neural Network (SNN) model using snntorch.

This module defines a simple rate-coded SNN with:
- 2 fully-connected layers
- Leaky Integrate-and-Fire (LIF) neurons
- 2 continuous outputs: Valence and Arousal

The network is designed to operate on spike-encoded feature vectors
derived from ResNet18 (512-D), but the input dimensionality is
configurable via the constructor.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import snntorch as snn
from snntorch import spikegen


class RateCodedSNN(nn.Module):
    """
    Simple SNN with 2 FC layers and LIF neurons.

    Input:
        - Either spike trains of shape (T, batch_size, in_features)
          with binary spikes in {0, 1}, or
        - Rate-coded vectors of shape (batch_size, in_features), in
          which case spikes are generated internally using
          snntorch.spikegen.rate over `time_steps`.

    Output:
        - Continuous firing rates of shape (batch_size, 2) representing
          Valence and Arousal.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int = 256,
        time_steps: int = 20,
        beta: float = 0.9,
        threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.time_steps = time_steps

        # Tunable LIF neuron parameters
        self.beta = beta
        self.threshold = threshold

        # Two fully-connected layers
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, 2)  # Valence, Arousal

        # LIF neuron layers
        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the SNN.

        Args:
            x:
                - If shape is (batch_size, in_features), treated as
                  rate-coded input in [0, 1] and converted to spikes
                  using spikegen.rate over `time_steps`.
                - If shape is (T, batch_size, in_features), treated as
                  a pre-encoded spike train.

        Returns:
            Tensor of shape (batch_size, 2) with continuous outputs
            corresponding to Valence and Arousal (mean firing rates
            over time of the output layer).
        """
        if x.dim() == 2:
            # x: (batch_size, in_features) -> (T, batch_size, in_features)
            x = spikegen.rate(x, num_steps=self.time_steps)
        elif x.dim() == 3:
            # assume already spike-encoded: (T, batch_size, in_features)
            if x.size(-1) != self.in_features:
                raise ValueError(
                    f"Expected in_features={self.in_features}, "
                    f"got {x.size(-1)}"
                )
        else:
            raise ValueError(
                "Input to RateCodedSNN must have shape "
                "(batch_size, in_features) or "
                "(time_steps, batch_size, in_features)"
            )

        time_steps, batch_size, _ = x.shape

        # Initialize hidden membrane potentials
        mem1 = self.lif1.init_leaky(batch_size=batch_size, num_inputs=self.hidden_features)
        mem2 = self.lif2.init_leaky(batch_size=batch_size, num_inputs=2)

        # Accumulate output spikes over time
        spk2_sum = torch.zeros(batch_size, 2, device=x.device, dtype=torch.float32)

        for t in range(time_steps):
            # Input at time t: (batch_size, in_features)
            xt = x[t]

            # Layer 1: FC -> LIF
            cur1 = self.fc1(xt)
            spk1, mem1 = self.lif1(cur1, mem1)

            # Layer 2: FC -> LIF
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk2_sum += spk2

        # Mean firing rate over time as continuous output
        out = spk2_sum / float(time_steps)
        return out


def load_snn_weights(
    weight_path: str,
    in_features: int,
    hidden_features: int = 256,
    time_steps: int = 20,
    beta: float = 0.9,
    threshold: float = 1.0,
    map_location: Optional[str | torch.device] = "cpu",
) -> RateCodedSNN:
    """
    Load a RateCodedSNN from a saved state dict.

    Args:
        weight_path: Path to the .pt/.pth file containing state_dict.
        in_features: Input feature dimensionality.
        hidden_features: Hidden layer size used when the model was trained.
        time_steps: Number of time steps used during training.
        beta: LIF decay rate used during training.
        threshold: LIF threshold used during training.
        map_location: Device mapping for torch.load.

    Returns:
        Instantiated RateCodedSNN with loaded weights.
    """
    model = RateCodedSNN(
        in_features=in_features,
        hidden_features=hidden_features,
        time_steps=time_steps,
        beta=beta,
        threshold=threshold,
    )
    state = torch.load(weight_path, map_location=map_location)
    model.load_state_dict(state)
    return model

