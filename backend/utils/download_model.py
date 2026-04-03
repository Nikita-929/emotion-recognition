import os
from pathlib import Path

from transformers import AutoImageProcessor, AutoModelForImageClassification
from speechbrain.inference.interfaces import foreign_class


# Avoid Windows symlink + telemetry issues with HuggingFace Hub
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def main() -> None:
    # Resolve absolute base path: .../backend/models
    backend_root = Path(__file__).resolve().parent.parent
    models_root = backend_root / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    # ---------- 1. Facial expression ViT ----------
    face_model_id = "mo-thecreator/vit-Facial-Expression-Recognition"
    face_path = models_root / "facial_emotion"
    face_path.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[Facial] Downloading {face_model_id} to {face_path} ...")
        face_processor = AutoImageProcessor.from_pretrained(face_model_id)
        face_model = AutoModelForImageClassification.from_pretrained(face_model_id)

        face_processor.save_pretrained(str(face_path))
        face_model.save_pretrained(str(face_path))
        print("[Facial] Download complete.")
    except Exception as e:
        print(f"[Facial] Failed to download or save model: {e!r}")

    # ---------- 2. Speech emotion Wav2Vec2 ----------
    speech_path = models_root / "speech_emotion"
    speech_path.mkdir(parents=True, exist_ok=True)

    try:
        print(
            f"[Speech] Downloading speechbrain/emotion-recognition-wav2vec2-IEMOCAP "
            f"to {speech_path} ..."
        )
        _ = foreign_class(
            source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
            savedir=str(speech_path),
        )
        print("[Speech] Download complete.")
    except Exception as e:
        print(f"[Speech] Failed to download or save model: {e!r}")

    print(f"All downloads attempted. Models directory: {models_root}")


if __name__ == "__main__":
    main()
