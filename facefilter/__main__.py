import base64
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "faces.db"
THRESHOLD = 0.363

detector = cv2.FaceDetectorYN.create(
    str(MODELS_DIR / "yunet.onnx"), "", (320, 320), score_threshold=0.7
)
recognizer = cv2.FaceRecognizerSF.create(str(MODELS_DIR / "sface.onnx"), "")

with closing(sqlite3.connect(DB_PATH)) as db, db:
    db.execute("""CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        embedding BLOB NOT NULL)""")

app = FastAPI()


@app.post("/api/detect")
async def detect_faces(file: UploadFile = File(...), imgMode: bool = False, threshold: float = THRESHOLD):
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise HTTPException(400, "Invalid image file")

    detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = detector.detect(img)
    faces = [] if faces is None else sorted(faces, key=lambda f: f[0])

    embs = []
    for face in faces:
        e = recognizer.feature(recognizer.alignCrop(img, face)).flatten()
        embs.append((e / np.linalg.norm(e)).astype(np.float32))

    canvas = img.copy()
    results = []
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        people = db.execute("SELECT id, name, embedding FROM people").fetchall()

        # best matches first, each person used once per photo
        pairs = sorted(
            ((float(e @ np.frombuffer(blob, np.float32)), i, pid, name)
             for i, e in enumerate(embs) for pid, name, blob in people),
            key=lambda p: p[0], reverse=True,
        )
        matches, used = {}, set()
        for score, i, pid, name in pairs:
            if score >= threshold and i not in matches and pid not in used:
                matches[i] = (pid, name)
                used.add(pid)

        for i, (face, emb) in enumerate(zip(faces, embs)):
            if i in matches:
                pid, name = matches[i]
            else:
                pid = db.execute("INSERT INTO people (embedding) VALUES (?)",
                                 (emb.tobytes(),)).lastrowid
                name = None

            label = name or f"Person {pid}"
            x, y, w, h = face[:4].astype(int).tolist()
            results.append({
                "id": pid,
                "label": label,
                "new": i not in matches,
                "box": [x, y, w, h],
                "score": round(float(face[-1]), 3),
                "embedding": emb.tolist(),
            })
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(canvas, label, (x, max(y - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    response = {"count": len(results), "faces": results}
    if imgMode:
        _, buf = cv2.imencode(".jpg", canvas)
        response["image"] = base64.b64encode(buf.tobytes()).decode()
    return response


@app.put("/api/people/{pid}")
def rename(pid: int, name: str):
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        if not db.execute("UPDATE people SET name=? WHERE id=?", (name, pid)).rowcount:
            raise HTTPException(404, "Person not found")
    return {"id": pid, "name": name}


@app.delete("/api/people/{pid}")
def delete(pid: int):
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        if not db.execute("DELETE FROM people WHERE id=?", (pid,)).rowcount:
            raise HTTPException(404, "Person not found")
    return {"deleted": pid}
