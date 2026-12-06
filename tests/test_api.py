"""Automated API tests for PRCP-1001 Rice Leaf Disease Detection."""

from pathlib import Path
from fastapi.testclient import TestClient

from app import ROOT_DIR, app


def _sample_image_path() -> Path:
    extract_dir = ROOT_DIR / "Data" / "extracted"
    for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png"):
        matches = list(extract_dir.rglob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError("No sample image found under Data/extracted/")


def test_health_and_classes():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok", "model_loaded": True}

        cls_res = client.get("/classes")
        assert cls_res.status_code == 200
        assert cls_res.json()["classes"] == [
            "Bacterial leaf blight",
            "Brown spot",
            "Leaf smut",
        ]


def test_predict_valid_image():
    img_path = _sample_image_path()
    with TestClient(app) as client:
        with open(img_path, "rb") as f:
            res = client.post("/predict", files={"file": (img_path.name, f, "image/jpeg")})
        assert res.status_code == 200
        body = res.json()
        assert body["predicted_disease"] in [
            "Bacterial leaf blight",
            "Brown spot",
            "Leaf smut",
        ]
        assert 0.0 <= body["confidence"] <= 1.0
        assert len(body["probabilities"]) == 3


def test_predict_invalid_image_returns_400():
    with TestClient(app) as client:
        res = client.post(
            "/predict",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert res.status_code == 400
