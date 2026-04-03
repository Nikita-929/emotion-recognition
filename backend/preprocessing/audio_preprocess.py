import librosa
import numpy as np

def extract_mfcc(audio, sr=16000):
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )
    return np.mean(mfcc, axis=1)
