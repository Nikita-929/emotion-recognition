import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from typing import Optional

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


# Base directory for the backend package
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACIAL_DIR = os.path.join(BASE_DIR, "models", "facial_emotion")

EMOTION_COORDINATES = {
    'happy': {'valence': 0.8, 'arousal': 0.6},
    'sad': {'valence': -0.8, 'arousal': -0.4},
    'angry': {'valence': -0.6, 'arousal': 0.8},
    'neutral': {'valence': 0.0, 'arousal': 0.0},
    'disgust': {'valence': -0.7, 'arousal': 0.3},
    'fear': {'valence': -0.6, 'arousal': 0.7},
    'surprise': {'valence': 0.4, 'arousal': 0.8}
}

_facial_processor: Optional[AutoImageProcessor] = None
_facial_model: Optional[AutoModelForImageClassification] = None


def _get_facial_models():
    """Lazy-load facial ViT processor + model from the local directory."""
    global _facial_processor, _facial_model

    if _facial_processor is None or _facial_model is None:
        if not os.path.isdir(FACIAL_DIR):
            raise RuntimeError(
                f"Facial emotion models not found at {FACIAL_DIR}. "
                "Run the download_model utility first."
            )

        _facial_processor = AutoImageProcessor.from_pretrained(FACIAL_DIR)
        _facial_model = AutoModelForImageClassification.from_pretrained(FACIAL_DIR)
        _facial_model.eval()

    return _facial_processor, _facial_model


def predict_face(image: Image.Image) -> dict:
    """
    Predict facial emotion label from a PIL image using the local ViT model.

    Args:
        image: PIL.Image object.

    Returns:
        Dictionary containing the emotion label, valence, and arousal.
    """
    processor, model = _get_facial_models()

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_class_id = int(logits.argmax(dim=-1).item())
    label = model.config.id2label.get(predicted_class_id, str(predicted_class_id)).lower()
    
    mapping = EMOTION_COORDINATES.get(label, EMOTION_COORDINATES['neutral'])
    
    return {
        "label": label,
        "valence": mapping["valence"],
        "arousal": mapping["arousal"]
    }

