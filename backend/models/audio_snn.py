"""
Audio SNN model: MFCC feature extractor + rate-coded FC SNN head.

Takes a mono audio waveform, extracts 13‑dimensional MFCC features with
librosa, encodes them into spikes over time using rate coding, and passes
them through a two-layer fully connected SNN with Leaky Integrate-and-Fire
(LIF) neurons to predict audio-based (valence, arousal).
"""
from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate, spikegen
from snntorch import utils as snn_utils

from preprocessing.audio_preprocess import extract_mfcc


TensorOrArray = Union[torch.Tensor, np.ndarray]


class AudioSNN(nn.Module):
    """Audio SNN: MFCC encoder + 2-layer FC LIF head for VA regression."""

    def __init__(
        self,
        num_timesteps: int = 20,
        hidden_dim: int = 64,
        beta: float = 0.9,
        sr: int = 16000,
        device: str | torch.device = "cpu",
    ) -> None:
        """
        Initialize the AudioSNN model.

        Args:
            num_timesteps: Number of SNN simulation steps for rate coding.
            hidden_dim: Hidden dimension of the FC SNN layer.
            beta: Membrane decay rate for LIF neurons.
            sr: Target sampling rate for librosa MFCC extraction.
            device: Device on which to place the SNN.
        """
        super().__init__()
        self.num_timesteps = int(num_timesteps)
        self.sr = int(sr)
        self.device = torch.device(device)

        feature_dim = 13  # 13 MFCC coefficients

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
    def _spike_encoding(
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
        feat_min = features.min(dim=1, keepdim=True).values
        feat_max = features.max(dim=1, keepdim=True).values
        denom = (feat_max - feat_min).clamp(min=1e-8)
        norm = (features - feat_min) / denom
        norm = norm.clamp(0.0, 1.0)

        spikes = spikegen.rate(norm, num_steps=num_timesteps)
        return spikes

    def _mfcc_batch(self, audio: TensorOrArray, sr: int | None = None) -> torch.Tensor:
        """
        Compute MFCC features for a batch of audio waveforms.

        Args:
            audio: 1D numpy array / tensor (T,) or 2D (batch, T).
            sr: Optional sampling rate override.

        Returns:
            Tensor of shape (batch, 13) with MFCC features.
        """
        target_sr = sr or self.sr

        if isinstance(audio, torch.Tensor):
            audio_np = audio.detach().cpu().numpy()
        else:
            audio_np = np.asarray(audio)

        if audio_np.ndim == 1:
            audio_np = audio_np[None, :]

        mfcc_list = []
        for i in range(audio_np.shape[0]):
            mfcc = extract_mfcc(audio_np[i].astype(np.float32), target_sr)
            mfcc_list.append(mfcc.astype(np.float32))

        feats = torch.from_numpy(np.stack(mfcc_list, axis=0)).to(self.device)
        return feats

    def forward(self, audio: TensorOrArray, sr: int | None = None) -> torch.Tensor:
        """
        Forward pass: audio -> MFCC -> spikes -> SNN -> (valence, arousal).

        Args:
            audio: 1D waveform (T,) or batch of waveforms (batch, T).
            sr: Optional sampling rate; defaults to the model's `sr`.

        Returns:
            Tensor of shape (batch, 2) with valence and arousal in [-1, 1].
        """
        # Extract MFCC features
        features = self._mfcc_batch(audio, sr=sr)  # (B, 13)

        # Spike encoding over time
        spikes = self._spike_encoding(features, self.num_timesteps)

        # Reset SNN hidden state before temporal rollout
        snn_utils.reset(self.snn)

        mem_last: torch.Tensor | None = None
        for t in range(self.num_timesteps):
            spk_out, mem_out = self.snn(spikes[t])
            mem_last = mem_out

        if mem_last is None:
            raise RuntimeError("Audio SNN did not produce membrane output.")

        va = self.readout(mem_last)
        return va


def build_audio_snn(
    num_timesteps: int = 20,
    hidden_dim: int = 64,
    beta: float = 0.9,
    sr: int = 16000,
    device: str | torch.device = "cpu",
) -> AudioSNN:
    """Factory function to build an AudioSNN with default hyperparameters."""
    return AudioSNN(
        num_timesteps=num_timesteps,
        hidden_dim=hidden_dim,
        beta=beta,
        sr=sr,
        device=device,
    )

