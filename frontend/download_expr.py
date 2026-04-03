import urllib.request
import os

files = [
    "face_expression_model-weights_manifest.json",
    "face_expression_model-shard1",
    "face_expression_model-shard2"
]

base_url = "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights/"
dest_dir = "c:/Users/kriti/Documents/Final Year Project/Code/full_Stack/frontend/public/models/"

os.makedirs(dest_dir, exist_ok=True)

for file in files:
    print(f"Downloading {file}...")
    try:
        urllib.request.urlretrieve(base_url + file, os.path.join(dest_dir, file))
        print(f"Downloaded {file}")
    except Exception as e:
        print(f"Error downloading {file}: {e}")
