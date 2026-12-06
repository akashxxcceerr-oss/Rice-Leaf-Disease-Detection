# PRCP-1001: Rice Leaf Disease Detection

Proof-of-concept 3-class rice leaf disease image classification project (`Bacterial leaf blight`, `Brown spot`, `Leaf smut`) built with TensorFlow/Keras and MobileNetV2 transfer learning.

> **Disclaimer:** Trained on `119` images (`83.33%` preliminary test accuracy on `18` images). Suitable as a proof of concept, not a field-ready diagnostic tool.

## Files
- `Rice-Leaf.ipynb` — Complete executed notebook (Data extraction, EDA, size-leakage crosstab, 4-model comparison, single test-set evaluation, and model export)
- `saved_model/rice_leaf_best_model.keras` — Saved fine-tuned MobileNetV2 model
- `saved_model/class_names.json` — Ordered class labels
- `app.py` — FastAPI REST inference service (`/health`, `/classes`, `/predict`)
- `streamlit_app.py` — Interactive Streamlit image upload UI
- `tests/test_api.py` — Automated API test suite
- `Dockerfile` — Containerized FastAPI deployment

## Run Locally
### FastAPI Server
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Swagger docs: `http://127.0.0.1:8000/docs`

### Streamlit UI
```bash
streamlit run streamlit_app.py
```

### Run Tests
```bash
pytest -v
```
