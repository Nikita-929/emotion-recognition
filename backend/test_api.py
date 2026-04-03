import json
import os
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parent

# Update these paths to point to a real test image and wav file
DEFAULT_IMAGE_PATH = BASE_DIR / "sample_image.jpg"
DEFAULT_AUDIO_PATH = BASE_DIR / "sample_audio.wav"

API_URL = "http://localhost:8000/predict"


def call_api(image_path: Path, audio_path: Path) -> None:
  if not image_path.is_file():
      raise FileNotFoundError(f"Image file not found: {image_path}")
  if not audio_path.is_file():
      raise FileNotFoundError(f"Audio file not found: {audio_path}")

  with image_path.open("rb") as img_f, audio_path.open("rb") as aud_f:
      files = {
          "image": ("image.jpg", img_f, "image/jpeg"),
          "audio": ("audio.wav", aud_f, "audio/wav"),
      }

      print(f"Sending request to {API_URL} ...")
      resp = requests.post(API_URL, files=files, timeout=60)

  print(f"Status code: {resp.status_code}")
  try:
      data = resp.json()
      print("JSON response:")
      print(json.dumps(data, indent=2))
  except Exception:
      print("Non-JSON response body:")
      print(resp.text)


def main() -> None:
  image_path = DEFAULT_IMAGE_PATH
  audio_path = DEFAULT_AUDIO_PATH

  # Allow overriding via environment variables if desired
  img_env = os.environ.get("TEST_IMAGE_PATH")
  wav_env = os.environ.get("TEST_AUDIO_PATH")
  if img_env:
      image_path = Path(img_env)
  if wav_env:
      audio_path = Path(wav_env)

  call_api(image_path, audio_path)


if __name__ == "__main__":
  main()

