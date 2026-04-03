import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import io
import io
import torch  # <--- Add this at the top of the file
from PIL import Image

from models_loader import predict_face


app = FastAPI(
    title="Emotion Recognition API",
    description="FastAPI backend for the facial emotion recognition system.",
    version="0.3.0",
)

# Allow local frontend during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for local dev WebSocket troubleshooting
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
):
    """
    Facial emotion prediction endpoint using high-level pretrained models.

    - Image: classified with ViT facial emotion model in models_loader.predict_face
    """
    # --- Image: UploadFile -> PIL.Image ---
    img_bytes = await image.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty image file.")

    try:
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    try:
        face_result = predict_face(pil_image)
    except Exception as e:
        logger.exception("Facial emotion prediction failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Facial prediction failed: {e}")

    return {
        "face_emotion": face_result["label"],
        "valence": face_result["valence"],
        "arousal": face_result["arousal"],
        "final_decision": face_result["label"],
    }


@app.websocket("/ws/emotion")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            try:
                # The frontend sends a JSON dict with a timestamp, followed by the raw image bytes
                msg = await websocket.receive()
                
                if "text" in msg:
                    # Ignore the JSON timestamp frame for now
                    continue
                
                if "bytes" not in msg:
                    continue
                    
                data = msg["bytes"]
                
                if not data:
                    continue
                
                # The frontend now sends ONLY the tightly cropped face image blob!
                try:
                    # Decode straight to PIL for the ViT model
                    pil_image = Image.open(io.BytesIO(data)).convert("RGB")
                    
                    # Run the emotion prediction model
                    face_result = predict_face(pil_image)
                    await websocket.send_json({
                        "box": None, # Frontend handles the box locally
                        "label": face_result["label"],
                        "valence": face_result["valence"],
                        "arousal": face_result["arousal"]
                    })
                except Exception as e:
                    logger.error(f"Prediction error: {e}")
                    await websocket.send_json({
                        "box": None, 
                        "label": "neutral",
                        "valence": 0.0,
                        "arousal": 0.0
                    })
            
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected")
                break
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
                # Don't break the loop, keep connection alive
                continue
                
    except Exception as e:
        logger.error(f"WebSocket fatal error: {e}")


@app.get("/")
async def root():
    return {
        "service": "emotion-recognition-api",
        "status": "ok",
        "message": "Emotion Recognition FastAPI backend is running.",
    }
