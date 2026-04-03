"""
Visual SNN model: ResNet18 feature extractor + rate-coded FC SNN head.

Takes a \(224 \times 224\) RGB image, extracts a 512‑D feature vector using a
pre-trained ResNet18 backbone, encodes features into spikes over time using
rate coding, and passes them through a two-layer fully connected SNN with
Leaky Integrate-and-Fire (LIF) neurons to predict (valence, arousal).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models

import snntorch as snn
from snntorch import surrogate, spikegen
from snntorch import utils as snn_utils


class VisualSNN(nn.Module):
    """Visual SNN: ResNet18 encoder + 2-layer FC LIF head for VA regression."""

    def __init__(
        self,
        num_timesteps: int = 20,
        hidden_dim: int = 128,
        beta: float = 0.9,
        device: str | torch.device = "cpu",
    ) -> None:
        """
        Initialize the VisualSNN model.

        Args:
            num_timesteps: Number of SNN simulation steps for rate coding.
            hidden_dim: Hidden dimension of the FC SNN layer.
            beta: Membrane decay rate for LIF neurons.
            device: Device on which to place the backbone and SNN.
        """
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        self.device = torch.device(device)

        # Pre-trained ResNet18 backbone, truncated before the final FC layer.
        resnet = models.resnet18(weights="IMAGENET1K_V1")
        # children()[:-1] -> everything up to global average pooling
        self.backbone = nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad = False

        feature_dim = 512  # ResNet18 penultimate layer dimension

        spike_grad = surrogate.fast_sigmoid()

        # Two-layer fully connected SNN head with LIF neurons.
        self.snn = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),
            nn.Linear(hidden_dim, 2),
            snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True, output=True),
        ).to(self.device)

        # Final non-spiking readout to constrain VA to [-1, 1].
        self.readout = nn.Tanh()

    @staticmethod
    def spike_encoding(
        features: torch.Tensor, num_timesteps: int
    ) -> torch.Tensor:
        """
        Rate-encode a batch of feature vectors into spike trains.

        Args:
            features: Tensor of shape (batch, feat_dim).
            num_timesteps: Number of timesteps for rate coding.

        Returns:
            Spike tensor of shape (num_timesteps, batch, feat_dim).
        """
        # Normalize features to [0, 1] for rate-based spike probabilities.
        # Small epsilon avoids division by zero when max == min.
        feat_min = features.min(dim=1, keepdim=True).values
        feat_max = features.max(dim=1, keepdim=True).values
        denom = (feat_max - feat_min).clamp(min=1e-8)
        norm = (features - feat_min) / denom
        norm = norm.clamp(0.0, 1.0)

        spikes = spikegen.rate(norm, num_steps=num_timesteps)
        return spikes

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 512-D CNN features from a batch of images.

        Args:
            images: Tensor of shape (batch, 3, 224, 224), preprocessed for ResNet18.

        Returns:
            Feature tensor of shape (batch, 512).
        """
        x = images.to(self.device)
        with torch.no_grad():
            feats = self.backbone(x)  # (B, 512, 1, 1)
        feats = feats.view(feats.size(0), -1)  # (B, 512)
        return feats

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: image -> features -> spikes -> SNN -> (valence, arousal).

        Args:
            images: Tensor of shape (batch, 3, 224, 224), normalized for ResNet18.

        Returns:
            Tensor of shape (batch, 2) with valence and arousal in [-1, 1].
        """
        batch_size = images.shape[0]

        # CNN feature extraction
        features = self.extract_features(images)  # (B, 512)

        # Spike encoding over time
        spikes = self.spike_encoding(features, self.num_timesteps)

        # Reset SNN hidden state before temporal rollout
        snn_utils.reset(self.snn)

        # Temporal loop: feed the same rate-coded feature spikes at each step
        mem_last: torch.Tensor | None = None
        for t in range(self.num_timesteps):
            spk_out, mem_out = self.snn(spikes[t])
            mem_last = mem_out

        if mem_last is None:
            raise RuntimeError("SNN did not produce membrane output.")

        # Map final membrane potentials to continuous VA in [-1, 1].
        va = self.readout(mem_last)
        return va


def build_visual_snn(
    num_timesteps: int = 20,
    hidden_dim: int = 128,
    beta: float = 0.9,
    device: str | torch.device = "cpu",
) -> VisualSNN:
    """Factory function to build a VisualSNN with default hyperparameters."""
    return VisualSNN(
        num_timesteps=num_timesteps,
        hidden_dim=hidden_dim,
        beta=beta,
        device=device,
    )

