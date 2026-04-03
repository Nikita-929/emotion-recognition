"""
Visual inference pipeline: CNN features -> spike encoding -> SNN -> (valence, arousal).
"""
import os
import sys
import numpy as np
import torch

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.cnn_extractor import get_cnn, extract_features
from models.snn_model import RateCodedSNN, load_snn_weights
from preprocessing.spike_encoding import features_to_rates, rate_encode, spikes_to_rates

# Lazy-loaded models
_cnn = None
_snn = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

VISUAL_SNN_PATH = os.path.join(ROOT, "models", "snn", "visual_snn.pt")
CNN_FEATURE_DIM = 512


def _get_cnn():
    global _cnn
    if _cnn is None:
        _cnn = get_cnn(pretrained=True)
        _cnn.to(_device)
        _cnn.eval()
    return _cnn


def _get_snn():
    global _snn
    if _snn is None:
        if os.path.exists(VISUAL_SNN_PATH):
            _snn = load_snn_weights(VISUAL_SNN_PATH, CNN_FEATURE_DIM)
        else:
            _snn = RateCodedSNN(CNN_FEATURE_DIM)
            _snn.eval()
        _snn.to(_device)
    return _snn


def snn_forward(rates_or_spikes, use_spikes=False):
    """Run SNN on rate vector or spike train. Returns (valence, arousal)."""
    if use_spikes and rates_or_spikes.ndim > 1:
        rates = spikes_to_rates(rates_or_spikes)
    else:
        rates = np.asarray(rates_or_spikes, dtype=np.float32).flatten()
    x = torch.from_numpy(rates).float().unsqueeze(0).to(_device)
    with torch.no_grad():
        out = _get_snn()(x)
    return out.cpu().numpy().flatten()


def visual_inference(face_frame):
    """Run full visual pipeline on a face image (BGR, any size). Returns (valence, arousal)."""
    cnn = _get_cnn()
    features = extract_features(cnn, face_frame, _device)
    rates = features_to_rates(features)
    return snn_forward(rates)
