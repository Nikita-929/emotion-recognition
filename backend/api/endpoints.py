from __future__ import annotations

import base64
import io
import json
import time
from typing import Any

import cv2
import librosa
import numpy as np
import torch
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from models.visual_snn import build_visual_snn
from models.audio_snn import build_audio_snn
from models.cnn_extractor import transform as visual_transform
from preprocessing.face_preprocess import extract_face
from utils.fusion import fuse_and_label
from utils.va_mapping import va_to_emotion


router = APIRouter()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Instantiate models once at import time to avoid per-request overhead.
_visual_snn = build_visual_snn(device=DEVICE)
_audio_snn = build_audio_snn(device=DEVICE)
_visual_snn.eval()
_audio_snn.eval()


class PredictRequest(BaseModel):
    """Request schema for /predict endpoint."""

    image_base64: str  # base64-encoded image (e.g., JPEG/PNG)
    audio_bytes: str  # base64-encoded audio blob (e.g., WAV bytes)


class PredictResponse(BaseModel):
    """Response schema for /predict endpoint."""

    emotion: str
    valence: float
    arousal: float
    latency_ms: float


def _decode_image(image_base64: str) -> np.ndarray:
    """Decode a base64-encoded image string into a BGR OpenCV frame."""
    try:
        img_data = base64.b64decode(image_base64)
        img_array = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")
    return frame


def _decode_audio(audio_b64: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode base64-encoded audio bytes and load with librosa."""
    try:
        audio_raw = base64.b64decode(audio_b64)
        audio_buf = io.BytesIO(audio_raw)
        audio, sr = librosa.load(audio_buf, sr=target_sr, mono=True)
    except Exception as e:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid audio data: {e}")

    if audio.size == 0:
        raise HTTPException(status_code=400, detail="Empty audio data.")
    return audio.astype(np.float32), sr


@router.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> Any:
    """
    Predict emotion from visual (face image) and audio inputs.

    Steps:
    - Decode base64 image, detect and crop face to 224x224 (BGR).
    - Decode base64 audio bytes, compute MFCC.
    - Run VisualSNN and AudioSNN to obtain VA estimates.
    - Fuse VA and map to a coarse emotion label via quadrant mapping.
    """
    t0 = time.perf_counter()

    # --- Visual pipeline ---
    frame = _decode_image(payload.image_base64)

    # Fast face extraction + resize to 224x224
    face_bgr = extract_face(frame)
    if face_bgr is None:
        raise HTTPException(status_code=400, detail="No face detected in image.")

    # Apply same transform as training / feature extractor
    img_tensor = visual_transform(face_bgr).unsqueeze(0)  # (1, 3, 224, 224)

    # --- Audio pipeline ---
    audio, sr = _decode_audio(payload.audio_bytes, target_sr=16000)

    with torch.no_grad():
        va_vis = _visual_snn(img_tensor).cpu().numpy().reshape(-1)
        va_aud = _audio_snn(audio, sr=sr).cpu().numpy().reshape(-1)

    fused_va, emotion = fuse_and_label(va_vis, va_aud)

    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PredictResponse(
        emotion=str(emotion),
        valence=float(fused_va[0]),
        arousal=float(fused_va[1]),
        latency_ms=float(latency_ms),
    )


@router.websocket("/ws")
async def emotion_stream(ws: WebSocket) -> None:
    """
    WebSocket endpoint for real-time visual emotion streaming.

    Expects messages of the form:
        {"image_base64": "<jpeg/PNG frame base64 string>"}

    Responds with:
        {"label": str, "valence": float, "arousal": float}
    """
    await ws.accept()
    try:
        while True:
            try:
                raw = await ws.receive_text()
            except WebSocketDisconnect:
                break

            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"error": "invalid_json"})
                continue

            image_b64 = payload.get("image_base64")
            if not isinstance(image_b64, str):
                await ws.send_json({"error": "image_base64_required"})
                continue

            try:
                frame = _decode_image(image_b64)
                face_bgr = extract_face(frame)
                if face_bgr is None:
                    await ws.send_json({"error": "no_face_detected"})
                    continue

                img_tensor = visual_transform(face_bgr).unsqueeze(0)

                with torch.no_grad():
                    va_vis = _visual_snn(img_tensor).cpu().numpy().reshape(-1)

                valence = float(va_vis[0])
                arousal = float(va_vis[1])
                label = va_to_emotion(valence, arousal)

                await ws.send_json(
                    {
                        "label": label,
                        "valence": valence,
                        "arousal": arousal,
                    }
                )
            except Exception:
                # Best-effort error reporting for the stream; keep connection alive
                await ws.send_json({"error": "internal_error"})
    finally:
        await ws.close()


