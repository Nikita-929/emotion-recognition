import urllib.request
import os

files = [
    "tiny_face_detector_model-weights_manifest.json",
    "tiny_face_detector_model-shard1"
]

base_url = "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights/"
dest_dir = "c:/Users/kriti/Documents/Final Year Project/Code/full_Stack/frontend/public/models/"

for file in files:
    print(f"Downloading {file}...")
    try:
        urllib.request.urlretrieve(base_url + file, os.path.join(dest_dir, file))
        print(f"Downloaded {file}")
    except Exception as e:
        print(f"Error downloading {file}: {e}")
