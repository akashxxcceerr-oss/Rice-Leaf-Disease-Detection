"""Streamlit web UI for PRCP-1001 Rice Leaf Disease Detection."""

import json
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "saved_model" / "rice_leaf_best_model.keras"
CLASSES_PATH = ROOT_DIR / "saved_model" / "class_names.json"
IMG_SIZE = 224

st.set_page_config(
    page_title="Rice Leaf Disease Detection",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    (ROOT_DIR / "styles.css").read_text(encoding="utf-8"),
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return model, class_names


st.markdown(
    """
    <header class="hero">
        <div class="hero-kicker"><span class="hero-mark">R</span> AGRICULTURAL RESEARCH · IMAGE ANALYSIS</div>
        <h1>Rice Leaf <span>Disease Detection</span></h1>
        <p>Upload a clear leaf photo to explore a machine-learning prediction across three common rice diseases.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="notice">
        <span class="notice-mark">i</span>
        <p><strong>Research prototype.</strong> Trained on 119 images, with 83.33% preliminary accuracy on an 18-image test set.
        Results are experimental and should not be used as a field diagnosis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.error("Model files not found in `saved_model/`. Run `Rice-Leaf.ipynb` first.")
    st.stop()

model, class_names = load_model_and_classes()

upload_column, guidance_column = st.columns([1.25, 0.75], gap="large")
with upload_column:
    st.markdown(
        '<div class="section-heading"><span class="section-index">01</span>'
        '<div><h2>Choose an image</h2><p>Start with a clear, well-lit photo of a single leaf.</p></div></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload a rice leaf image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, JPEG, PNG, BMP.",
    )

with guidance_column:
    st.markdown(
        """
        <div class="guidance-card">
            <p class="card-eyebrow">FOR A BETTER RESULT</p>
            <ul>
                <li>Keep the leaf in focus</li>
                <li>Use even, natural lighting</li>
                <li>Include one leaf in the frame</li>
            </ul>
            <div class="class-list"><span>ASSESSED CLASSES</span>
                <p>Bacterial leaf blight <b>·</b> Brown spot <b>·</b> Leaf smut</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not decode image. Please upload a valid image file.")
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
        x = np.expand_dims(img_resized, axis=0)
        probs = model.predict(x, verbose=0)[0]
        best_idx = int(np.argmax(probs))

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-heading"><span class="section-index">02</span>'
            '<div><h2>Analysis</h2><p>Review the image and the model’s estimated class probabilities.</p></div></div>',
            unsafe_allow_html=True,
        )
        image_column, result_column = st.columns([1, 1], gap="large")
        with image_column:
            st.image(img_rgb, caption=uploaded.name, use_container_width=True)
        with result_column:
            disease = escape(str(class_names[best_idx]))
            confidence = float(probs[best_idx])
            st.markdown(
                f"""
                <div class="result-card">
                    <p class="card-eyebrow">TOP PREDICTION</p>
                    <h3>{disease}</h3>
                    <p class="result-caption">Model confidence</p>
                    <div class="confidence-value">{confidence * 100:.1f}<span>%</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(confidence)
            st.markdown(
                '<p class="confidence-note">Confidence is the model’s estimate, not a measure of diagnostic certainty.</p>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="probability-heading">CLASS PROBABILITIES</div>', unsafe_allow_html=True)
            for name, probability in sorted(
                zip(class_names, probs), key=lambda item: float(item[1]), reverse=True
            ):
                st.markdown(
                    f'<div class="probability-label"><span>{escape(str(name))}</span>'
                    f'<strong>{float(probability) * 100:.1f}%</strong></div>',
                    unsafe_allow_html=True,
                )
                st.progress(float(probability))
