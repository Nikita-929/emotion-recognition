"""
Audio inference pipeline: MFCC -> rate encoding -> SNN -> (valence, arousal).
"""
import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.audio_preprocess import extract_mfcc
from preprocessing.spike_encoding import features_to_rates
from models.snn_model import RateCodedSNN, load_snn_weights

_audio_snn = None
_device = "cuda" if torch.cuda.is_available() else "cpu"
AUDIO_FEATURE_DIM = 13
AUDIO_SNN_PATH = os.path.join(ROOT, "models", "snn", "audio_snn.pt")


def _get_snn():
    global _audio_snn
    if _audio_snn is None:
        if os.path.exists(AUDIO_SNN_PATH):
            _audio_snn = load_snn_weights(AUDIO_SNN_PATH, AUDIO_FEATURE_DIM)
        else:
            _audio_snn = RateCodedSNN(AUDIO_FEATURE_DIM)
            _audio_snn.eval()
        _audio_snn.to(_device)
    return _audio_snn


def audio_inference(audio, sr=16000):
    """Run full audio pipeline. Returns (valence, arousal)."""
    mfcc = extract_mfcc(audio, sr)
    rates = features_to_rates(mfcc)
    x = torch.from_numpy(rates).float().unsqueeze(0).to(_device)
    with torch.no_grad():
        out = _get_snn()(x)
    return out.cpu().numpy().flatten()
