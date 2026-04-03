"""
Late fusion utilities for combining visual and audio VA estimates.

This module implements a simple late-fusion strategy that:
- takes valence/arousal outputs from the visual and audio SNNs,
- fuses them into a single VA estimate, and
- maps the fused VA point to a coarse emotion label based on quadrants:

    - Happy: high valence, high arousal
    - Calm:  high valence, low arousal
    - Sad:   low valence,  low arousal
    - Anger: low valence,  high arousal
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray]


def fuse_va(
    va_visual: ArrayLike,
    va_audio: ArrayLike,
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Perform late fusion of visual and audio VA estimates.

    Args:
        va_visual: Visual VA estimate, shape (2,) or (N, 2).
        va_audio: Audio VA estimate, shape (2,) or (N, 2).
        alpha: Weight for the visual modality. The audio weight is (1 - alpha).

    Returns:
        Fused VA estimate as a NumPy array of shape (2,) or (N, 2).
    """
    v = np.asarray(va_visual, dtype=np.float32)
    a = np.asarray(va_audio, dtype=np.float32)

    if v.shape != a.shape:
        raise ValueError(f"Shape mismatch in fuse_va: {v.shape} vs {a.shape}")

    fused = alpha * v + (1.0 - alpha) * a
    return fused


def va_to_quadrant_emotion(
    valence: float,
    arousal: float,
    v_thresh: float = 0.0,
    a_thresh: float = 0.0,
) -> str:
    """
    Map a single (valence, arousal) point to a coarse emotion label.

    Quadrant-based mapping:
        - valence >= v_thresh, arousal >= a_thresh -> "happy"
        - valence >= v_thresh, arousal <  a_thresh -> "calm"
        - valence <  v_thresh, arousal <  a_thresh -> "sad"
        - valence <  v_thresh, arousal >= a_thresh -> "anger"

    Args:
        valence: Valence coordinate in [-1, 1].
        arousal: Arousal coordinate in [-1, 1].
        v_thresh: Threshold to distinguish high vs low valence.
        a_thresh: Threshold to distinguish high vs low arousal.

    Returns:
        One of: "happy", "calm", "sad", "anger".
    """
    if valence >= v_thresh and arousal >= a_thresh:
        return "happy"
    if valence >= v_thresh and arousal < a_thresh:
        return "calm"
    if valence < v_thresh and arousal < a_thresh:
        return "sad"
    return "anger"


def fuse_and_label(
    va_visual: ArrayLike,
    va_audio: ArrayLike,
    alpha: float = 0.6,
    v_thresh: float = 0.0,
    a_thresh: float = 0.0,
) -> Tuple[np.ndarray, Union[str, List[str]]]:
    """
    Fuse visual and audio VA estimates and map them to emotion labels.

    Args:
        va_visual: Visual VA estimate, shape (2,) or (N, 2).
        va_audio: Audio VA estimate, shape (2,) or (N, 2).
        alpha: Weight for visual modality in late fusion.
        v_thresh: Valence threshold for quadrant mapping.
        a_thresh: Arousal threshold for quadrant mapping.

    Returns:
        A tuple of:
            - fused VA array of shape (2,) or (N, 2)
            - corresponding label (str) or list of labels (length N)
    """
    fused = fuse_va(va_visual, va_audio, alpha=alpha)

    if fused.ndim == 1:
        v, a = float(fused[0]), float(fused[1])
        label = va_to_quadrant_emotion(v, a, v_thresh=v_thresh, a_thresh=a_thresh)
        return fused, label

    labels: List[str] = []
    for v, a in fused:
        labels.append(
            va_to_quadrant_emotion(float(v), float(a), v_thresh=v_thresh, a_thresh=a_thresh)
        )
    return fused, labels

