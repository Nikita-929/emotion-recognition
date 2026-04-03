"""
Realtime Multimodal Emotion Recognition using Streamlit.
"""

import streamlit as st
import cv2
import numpy as np
import time
import threading
import queue
from PIL import Image

from ..emotion_ai.face_model import FaceEmotionModel
from ..emotion_ai.speech_model import SpeechEmotionModel
from ..emotion_ai.fusion import fuse_emotions
from ..emotion_ai.valence_arousal import get_va_for_emotion
from ..emotion_ai.utils import detect_face, draw_face_rectangle, crop_face

# Global variables for models
face_model = None
speech_model = None

# Queues for audio data
audio_queue = queue.Queue(maxsize=10)

# Frame counters for optimization
frame_count = 0
last_speech_time = 0

# Current predictions
current_face_probs = {}
current_speech_probs = {}
current_emotion = "neutral"
current_va = (0.0, 0.0)

def load_models():
    """Load the models at startup."""
    global face_model, speech_model
    try:
        face_model = FaceEmotionModel()
        speech_model = SpeechEmotionModel()
        st.success("Models loaded successfully!")
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

def warmup_models():
    """Warm up the models with dummy data."""
    # Dummy face image
    dummy_face = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    if face_model:
        face_model.predict(dummy_face)

    # Dummy audio
    dummy_audio = np.random.randn(16000)  # 1 second at 16kHz
    if speech_model:
        speech_model.predict(dummy_audio)

    st.info("Models warmed up!")

def audio_capture_thread():
    """Thread to capture audio continuously."""
    import sounddevice as sd

    def callback(indata, frames, time, status):
        if status:
            print(status)
        try:
            audio_queue.put(indata.flatten(), block=False)
        except queue.Full:
            pass  # Drop old audio if queue is full

    with sd.InputStream(callback=callback, channels=1, samplerate=16000, blocksize=8000):  # 0.5 sec blocks
        while True:
            time.sleep(0.1)

def process_frame(frame):
    """Process a single frame for emotion recognition."""
    global frame_count, last_speech_time, current_face_probs, current_speech_probs, current_emotion, current_va

    # Resize frame
    frame = cv2.resize(frame, (640, 480))

    # Detect face
    face_bbox = detect_face(frame)
    if face_bbox:
        draw_face_rectangle(frame, face_bbox)

        # Run face emotion every 5 frames
        if frame_count % 5 == 0:
            face_img = crop_face(frame, face_bbox)
            if face_img is not None:
                current_face_probs = face_model.predict(face_img)

    # Run speech emotion every 2 seconds
    current_time = time.time()
    if current_time - last_speech_time > 2.0:
        try:
            audio_data = audio_queue.get_nowait()
            current_speech_probs = speech_model.predict(audio_data)
            last_speech_time = current_time
        except queue.Empty:
            pass

    # Fuse predictions
    if current_face_probs and current_speech_probs:
        current_emotion, _ = fuse_emotions(current_face_probs, current_speech_probs)
        current_va = get_va_for_emotion(current_emotion)

    # Draw text
    if face_bbox:
        x, y, w, h = face_bbox
        text = f"Emotion: {current_emotion.capitalize()}\nV: {current_va[0]:.2f}   A: {current_va[1]:.2f}"
        y_offset = y - 10 if y - 10 > 10 else y + h + 10
        for i, line in enumerate(text.split('\n')):
            cv2.putText(frame, line, (x, y_offset + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    frame_count += 1
    return frame

def main():
    st.title("Realtime Multimodal Emotion Recognition")

    # Load models
    if face_model is None or speech_model is None:
        load_models()
        warmup_models()

    # Start audio capture thread
    if not hasattr(st.session_state, 'audio_thread'):
        st.session_state.audio_thread = threading.Thread(target=audio_capture_thread, daemon=True)
        st.session_state.audio_thread.start()

    # Webcam input
    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.error("Failed to capture frame")
            break

        # Process frame
        processed_frame = process_frame(frame)

        # Convert to RGB for Streamlit
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

        # Display
        FRAME_WINDOW.image(processed_frame)

        time.sleep(0.03)  # ~30 FPS

    camera.release()

if __name__ == "__main__":
    main()
