"""FastAPI application entry point.

Run with::

    uv run uvicorn facekey.api.main:app --reload
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from facekey import __version__
from facekey.api import routes_bank, routes_users, ws_auth, ws_enroll
from facekey.api.errors import install_error_handlers
from facekey.api.frames import FrameProcessor
from facekey.api.runtime import Runtime
from facekey.config import Settings, get_settings


class HealthResponse(BaseModel):
    """Response body of ``GET /health``."""

    status: str
    version: str
    models: dict[str, bool]
    """Which required model files are present locally."""


def create_app(
    settings: Settings | None = None,
    *,
    processor_factory: Callable[[], FrameProcessor] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the FastAPI application (factory, so tests can inject everything)."""
    settings = settings or get_settings()
    runtime = Runtime(settings, processor_factory, clock)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Close the database when the server stops."""
        yield
        runtime.close()

    app = FastAPI(title="FaceKey", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime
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

    install_error_handlers(app)
    app.include_router(routes_users.router)
    app.include_router(routes_bank.router)
    app.include_router(ws_enroll.router)
    app.include_router(ws_auth.router)
    return app


app = create_app()
