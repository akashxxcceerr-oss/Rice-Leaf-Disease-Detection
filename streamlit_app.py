"""Streamlit web UI for PRCP-1001 Rice Leaf Disease Detection."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "saved_model" / "rice_leaf_best_model.keras"
CLASSES_PATH = ROOT_DIR / "saved_model" / "class_names.json"
IMG_SIZE = 224

st.set_page_config(page_title="Rice Leaf Disease Detection", layout="centered")


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return model, class_names


st.title("Rice Leaf Disease Detection")
st.warning(
    "Proof-of-concept model trained on 119 images (83.33% preliminary test accuracy on 18 images). "
    "Not a field-ready diagnostic system."
)

if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.error("Model files not found in `saved_model/`. Run `Rice-Leaf.ipynb` first.")
    st.stop()

model, class_names = load_model_and_classes()

uploaded = st.file_uploader("Upload a rice leaf image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp"])
if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not decode image. Please upload a valid image file.")
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        st.image(img_rgb, caption=uploaded.name, use_container_width=True)

        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
        x = np.expand_dims(img_resized, axis=0)
        probs = model.predict(x, verbose=0)[0]
        best_idx = int(np.argmax(probs))

        st.success(f"Predicted Disease: **{class_names[best_idx]}** ({probs[best_idx]*100:.2f}% confidence)")
        prob_df = pd.DataFrame({"Disease": class_names, "Probability": probs}).set_index("Disease")
        st.bar_chart(prob_df)
