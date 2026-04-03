"""
Valence-Arousal (VA) mapping utilities.
Maps discrete emotion labels to (valence, arousal) coordinates and back.
"""
import numpy as np

# Standard valence-arousal coordinates for basic emotions (Russell's circumplex)
EMOTION_VA = {
    "happy": (0.8, 0.6),
    "sad": (-0.7, -0.5),
    "angry": (-0.6, 0.7),
    "neutral": (0.0, 0.0),
    "fear": (-0.6, 0.6),
    "disgust": (-0.7, 0.5),
    "surprise": (0.4, 0.7),
}

EMOTIONS = list(EMOTION_VA.keys())


def emotion_to_va(label: str):
    """Map an emotion label (e.g., 'happy') to (valence, arousal)."""
    label = label.lower().strip()
    return EMOTION_VA.get(label, (0.0, 0.0))


def va_to_emotion(valence: float, arousal: float):
    """Map valence/arousal coordinates to a discrete emotion label."""
    best = "neutral"
    best_dist = float("inf")
    for emo, (v, a) in EMOTION_VA.items():
        d = (valence - v) ** 2 + (arousal - a) ** 2
        if d < best_dist:
            best_dist = d
            best = emo
    return best
