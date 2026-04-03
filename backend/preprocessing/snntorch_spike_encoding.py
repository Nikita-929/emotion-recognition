"""
Spike encoding utilities using snntorch.

This module provides a helper to convert 512-dimensional feature vectors
(e.g., from a ResNet18 feature extractor) into spike trains over time
using rate coding.
"""

from __future__ import annotations

from typing import Union

import torch
from snntorch import spikegen


TensorLike = Union[torch.Tensor]


def rate_encode_features(
    features: TensorLike,
    time_steps: int = 20,
) -> torch.Tensor:
    """
    Rate-encode 512-D feature vectors into spike trains over `time_steps`.

    The input features are first normalized to [0, 1] per-sample, then
    snntorch.spikegen.rate is used to generate Bernoulli spike trains.

    Args:
        features:
            A tensor of shape (batch_size, 512) or (512,) containing
            ResNet18 feature vectors.
        time_steps:
            Number of time steps in the spike train (default: 20).

    Returns:
        torch.Tensor:
            Spike train of shape (time_steps, batch_size, 512).
    """
    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features, dtype=torch.float32)
    else:
        features = features.to(dtype=torch.float32)

    # Ensure shape is (batch_size, 512)
    if features.dim() == 1:
        features = features.unsqueeze(0)  # (1, 512)

    if features.size(-1) != 512:
        raise ValueError(
            f"Expected feature dimension 512, got {features.size(-1)}"
        )

    # Per-sample min-max normalization to [0, 1]
    f_min = features.min(dim=1, keepdim=True).values
    f_max = features.max(dim=1, keepdim=True).values
    denom = (f_max - f_min).clamp_min(1e-8)
    features_norm = (features - f_min) / denom

    # snntorch.spikegen.rate returns shape (time_steps, *features_norm.shape)
    spikes = spikegen.rate(features_norm, num_steps=time_steps)

    # spikes shape: (time_steps, batch_size, 512)
    return spikes

