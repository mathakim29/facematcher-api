import base64
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
import uvicorn 


from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
app = FastAPI()

MODELS_DIR = Path(__file__).resolve().parent / "models"

detector = cv2.FaceDetectorYN.create(
    str(MODELS_DIR / "yunet.onnx"), "", (320, 320), score_threshold=0.7
)
recognizer = cv2.FaceRecognizerSF.create(str(MODELS_DIR / "sface.onnx"), "")
lock = Lock()  # the models are shared between requests


def recognize(image: bytes, draw: bool = False) -> dict:
    data = np.frombuffer(image, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError("Invalid image file")

    with lock:
        detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = detector.detect(img)
        faces = [] if faces is None else sorted(faces, key=lambda f: f[0])
        embs = [recognizer.feature(recognizer.alignCrop(img, f)).flatten()
                for f in faces]

    canvas = img.copy()
    results = []
    for i, (face, emb) in enumerate(zip(faces, embs)):
        x, y, w, h = face[:4].astype(int).tolist()
        results.append({
            "box": [x, y, w, h],
            "score": round(float(face[-1]), 3),
            "embedding": (emb / np.linalg.norm(emb)).tolist(),
        })
        if draw:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(canvas, str(i), (x, max(y - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    response = {"count": len(results), "faces": results}
    if draw:
        _, buf = cv2.imencode(".jpg", canvas)
        response["image"] = base64.b64encode(buf.tobytes()).decode()
    return response

THRESHOLD = 0.363
def compare(image1: bytes, image2: bytes, threshold: float = THRESHOLD) -> dict:
    first = recognize(image1)["faces"]
    group = recognize(image2)["faces"]
    if len(first) != 1:
        raise ValueError(f"Image 1 must have exactly one face, found {len(first)}")
    if not group:
        raise ValueError("No face found in image 2")

    target = first[0]["embedding"]
    faces = []
    for i, f in enumerate(group):
        similarity = float(np.dot(target, f["embedding"]))
        faces.append({
            "face": i,
            "box": f["box"],
            "similarity": round(similarity, 3),
            "match": similarity >= threshold,
        })

    best = max(faces, key=lambda f: f["similarity"])
    return {"faces": faces, "best": best if best["match"] else None}

@app.get("/")
def index():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")

@app.post("/api/compare")
def compare_faces(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    try:
        return compare(file1.file.read(), file2.file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.post("/api/detect")
def detect_faces(file: UploadFile = File(...), imgMode: bool = False):
    try:
        return recognize(file.file.read(), imgMode)
    except ValueError as e:
        raise HTTPException(400, str(e))



def main():
    uvicorn.run(
        "facematcher:app",
        host="127.0.0.1",
        port=8771,
        reload=True,
    )

