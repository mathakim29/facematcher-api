import hashlib
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
DIR = Path(__file__).resolve().parent / "app" / "models"

MODELS = {
    "yunet.onnx": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "sface.onnx": (
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}

DIR.mkdir(parents=True, exist_ok=True)

for name, (path, sha) in MODELS.items():
    dest = DIR / name
    if not dest.exists():
        print(f"Downloading {name}...")
        urlretrieve(f"{BASE}/{path}", dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
        dest.unlink()
        raise SystemExit(f"Checksum mismatch: {name}, run again")