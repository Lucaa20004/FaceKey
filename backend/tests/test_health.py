"""Tests for the FastAPI app skeleton."""

from pathlib import Path

from fastapi.testclient import TestClient

from facekey import __version__
from facekey.api.main import create_app
from facekey.config import Settings


def test_health_ok(tmp_path: Path) -> None:
    """/health returns ok, the version and a missing model."""
    client = TestClient(create_app(Settings(models_dir=tmp_path)))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["models"] == {"face_landmarker": False, "face_recognition": False}


def test_health_reports_present_model(tmp_path: Path) -> None:
    """/health reports the model once the file exists."""
    settings = Settings(models_dir=tmp_path)
    settings.face_landmarker_path.write_bytes(b"x")
    client = TestClient(create_app(settings))
    assert client.get("/health").json()["models"]["face_landmarker"] is True


def test_cors_allows_frontend_origin(tmp_path: Path) -> None:
    """The Vite dev origin is allowed by CORS."""
    client = TestClient(create_app(Settings(models_dir=tmp_path)))
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_health_reports_face_recognition_model(tmp_path: Path) -> None:
    """/health reports the InsightFace model once its .onnx files exist."""
    settings = Settings(models_dir=tmp_path)
    settings.insightface_model_dir.mkdir(parents=True)
    (settings.insightface_model_dir / "w600k_r50.onnx").write_bytes(b"x")
    client = TestClient(create_app(settings))
    assert client.get("/health").json()["models"]["face_recognition"] is True
