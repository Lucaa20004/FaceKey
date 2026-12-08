"""Identity layer: face embeddings (InsightFace ArcFace) and cosine similarity.

An *embedding* is a 512-number vector describing what a face looks like. Embeddings
of the same person point in a similar direction, so we compare them with cosine
similarity (1 = identical direction, ~0 = unrelated). Enrollment averages several
embeddings into one *template*; authentication compares new embeddings with it.

This is 1:1 verification only ("is this the claimed user?"), never 1:N search.
Only InsightFace's detection and recognition models are loaded: no age or gender
estimation, FaceKey has no reason to infer those.

The pure functions (normalize, similarity, templates) need no model and are what the
verifier and the tests use. :class:`FaceEmbedder` wraps the actual model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from facekey.config import Settings

#: InsightFace modules we load. Deliberately excludes "genderage" and landmark models.
ALLOWED_MODULES = ("detection", "recognition")


# ----------------------------------------------------------------- pure math
def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a float32 copy of a 1-D vector scaled to length 1."""
    v = np.asarray(vector, dtype=np.float32)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("embedding must be a non-empty 1-D vector")
    if not np.all(np.isfinite(v)):
        raise ValueError("embedding contains NaN or infinite values")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return v / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings, in [-1, 1] (1 = same direction)."""
    a_n, b_n = l2_normalize(a), l2_normalize(b)
    if a_n.shape != b_n.shape:
        raise ValueError(f"embedding sizes differ: {a_n.shape} vs {b_n.shape}")
    return float(np.clip(np.dot(a_n, b_n), -1.0, 1.0))


def is_same_person(similarity: float, threshold: float) -> bool:
    """True if a similarity reaches the identity threshold (``Settings.identity_threshold``)."""
    return similarity >= threshold


def build_template(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """Identity template: mean of the L2-normalized embeddings, normalized again.

    Normalizing first gives every frame the same weight, whatever its raw length.
    """
    if len(embeddings) == 0:
        raise ValueError("need at least one embedding to build a template")
    normalized = [l2_normalize(e) for e in embeddings]
    if len({e.shape for e in normalized}) != 1:
        raise ValueError("all embeddings must have the same size")
    return l2_normalize(np.mean(normalized, axis=0))


def template_consistency(embeddings: Sequence[np.ndarray], template: np.ndarray) -> np.ndarray:
    """Similarity of each embedding to the template (low values = outlier frames).

    Lets enrollment spot frames where someone else, or no proper face, was captured.
    """
    return np.array([cosine_similarity(e, template) for e in embeddings], dtype=np.float32)


class TemplateBuilder:
    """Collects embeddings until ``target_count`` is reached, then builds a template."""

    def __init__(self, target_count: int) -> None:
        """Start an empty collection that needs ``target_count`` embeddings."""
        if target_count < 1:
            raise ValueError("target_count must be >= 1")
        self.target_count = target_count
        self._embeddings: list[np.ndarray] = []

    @property
    def count(self) -> int:
        """Number of embeddings collected so far."""
        return len(self._embeddings)

    @property
    def is_complete(self) -> bool:
        """True once enough embeddings have been collected."""
        return self.count >= self.target_count

    def add(self, embedding: np.ndarray) -> bool:
        """Add one embedding (ignored once complete); return ``is_complete``."""
        if not self.is_complete:
            self._embeddings.append(l2_normalize(embedding))
        return self.is_complete

    def build(self) -> np.ndarray:
        """Build the template; raises if not enough embeddings were collected."""
        if not self.is_complete:
            raise ValueError(f"only {self.count}/{self.target_count} embeddings collected")
        return build_template(self._embeddings)


# ------------------------------------------------------------- model wrapper
@dataclass(frozen=True)
class FaceEmbedding:
    """One detected face: normalized embedding, bounding box and detector confidence."""

    embedding: np.ndarray
    bbox: tuple[float, float, float, float]
    """x1, y1, x2, y2 in pixels."""
    det_score: float

    @property
    def area(self) -> float:
        """Bounding-box area in pixels (bigger = closer to the camera)."""
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def load_face_analysis(model_name: str, root: Path, det_size: int, det_threshold: float) -> Any:
    """Create and prepare InsightFace's ``FaceAnalysis`` on CPU (downloads on first use)."""
    from insightface.app import FaceAnalysis  # heavy import, only when actually needed

    app = FaceAnalysis(
        name=model_name,
        root=str(root),
        allowed_modules=list(ALLOWED_MODULES),
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_thresh=det_threshold, det_size=(det_size, det_size))
    return app


class FaceEmbedder:
    """Turns a camera image into face embeddings using InsightFace ``buffalo_l``."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        root: Path = Path("models"),
        *,
        det_size: int = 640,
        det_threshold: float = 0.5,
    ) -> None:
        """Load the detection + recognition models (a few seconds on first call)."""
        self._app = load_face_analysis(model_name, root, det_size, det_threshold)

    @classmethod
    def from_settings(cls, settings: Settings) -> FaceEmbedder:
        """Create an embedder configured from :class:`Settings`."""
        return cls(
            settings.insightface_model_name,
            settings.models_dir,
            det_size=settings.identity_det_size,
            det_threshold=settings.identity_det_threshold,
        )

    def embed_all(self, image_bgr: np.ndarray) -> list[FaceEmbedding]:
        """All faces in a BGR image (OpenCV order), largest first."""
        faces = []
        for face in self._app.get(image_bgr):
            if face.embedding is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in face.bbox[:4])
            faces.append(
                FaceEmbedding(
                    embedding=l2_normalize(face.embedding),
                    bbox=(x1, y1, x2, y2),
                    det_score=float(face.det_score),
                )
            )
        return sorted(faces, key=lambda f: f.area, reverse=True)

    def embed_primary(self, image_bgr: np.ndarray) -> FaceEmbedding | None:
        """The largest face in a BGR image, or ``None`` if no face is found."""
        faces = self.embed_all(image_bgr)
        return faces[0] if faces else None
