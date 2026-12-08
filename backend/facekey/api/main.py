"""FastAPI application entry point.

Run with::

    uv run uvicorn facekey.api.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from facekey import __version__
from facekey.config import Settings, get_settings


class HealthResponse(BaseModel):
    """Response body of ``GET /health``."""

    status: str
    version: str
    models: dict[str, bool]
    """Which required model files are present locally."""


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application (factory, so tests can inject settings)."""
    settings = settings or get_settings()

    app = FastAPI(title="FaceKey", version=__version__)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness probe for the frontend and scripts."""
        return HealthResponse(
            status="ok",
            version=__version__,
            models={
                "face_landmarker": settings.face_landmarker_path.is_file(),
                "face_recognition": any(settings.insightface_model_dir.glob("*.onnx")),
            },
        )

    return app


app = create_app()
