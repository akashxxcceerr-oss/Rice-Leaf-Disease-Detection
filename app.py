"""FastAPI inference service for PRCP-1001 Rice Leaf Disease Detection."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "saved_model" / "rice_leaf_best_model.keras"
CLASSES_PATH = ROOT_DIR / "saved_model" / "class_names.json"
IMG_SIZE = 224

state: Dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        raise RuntimeError(
            "Saved model or class_names.json not found in saved_model/. Run Rice-Leaf.ipynb first."
        )
    state["model"] = tf.keras.models.load_model(MODEL_PATH)
    state["class_names"] = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    yield
    state.clear()


app = FastAPI(
    title="PRCP-1001 Rice Leaf Disease Detection API",
    description="Proof-of-concept REST API classifying rice leaf images into 3 disease classes.",
    version="1.0.0",
    lifespan=lifespan,
)


def _preprocess_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to RGB 224x224 float32 in 0-255 range."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(img_resized.astype(np.float32), axis=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/classes")
def classes():
    return {"classes": state.get("class_names", [])}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    x = _preprocess_image_bytes(raw_bytes)
    model = state["model"]
    class_names = state["class_names"]

    probs = model.predict(x, verbose=0)[0]
    best_idx = int(np.argmax(probs))

    return {
        "filename": file.filename,
        "predicted_disease": class_names[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(class_names, probs)
        },
        "note": "Proof-of-concept model trained on 119 images; not for field diagnosis.",
    }
