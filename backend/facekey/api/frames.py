"""From JPEG bytes to :class:`FrameFeatures`. Images exist only in memory, briefly.

The size of an image is read from the JPEG header before decoding, because a tiny file
can claim to be gigantic and would otherwise exhaust the memory.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import Protocol

import cv2
import numpy as np

from facekey.api.errors import StreamError
from facekey.config import Settings
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import FaceEmbedder, FaceEmbedding

#: JPEG "start of frame" markers, which hold the image size (C4, C8, CC are others).
_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


class FrameProcessor(Protocol):
    """Extracts features from the frames of ONE video stream."""

    def process(self, data: bytes, timestamp: float, *, embed: bool) -> FrameFeatures:
        """Analyze one encoded frame; also run face recognition if ``embed``."""
        ...

    def close(self) -> None:
        """Release the stream's resources."""
        ...


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG header, or ``None`` if it is not a valid JPEG."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # padding
            i += 1
            continue
        if marker in _SOF_MARKERS:
            height = int.from_bytes(data[i + 5 : i + 7], "big")
            width = int.from_bytes(data[i + 7 : i + 9], "big")
            return (width, height) if width and height else None
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if length < 2:
            return None
        i += 2 + length
    return None


def decode_jpeg(data: bytes, settings: Settings) -> np.ndarray:
    """Decode a JPEG to a BGR image; raises :class:`StreamError` if unacceptable."""
    size = jpeg_size(data)
    if size is None:
        raise StreamError("BAD_FRAME", "Frames must be JPEG images")
    if size[0] * size[1] > settings.ws_max_frame_pixels:
        raise StreamError("FRAME_TOO_LARGE", "The image is too large")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise StreamError("BAD_FRAME", "Frames must be JPEG images")
    return image


class SharedEmbedder:
    """The face recognition model, loaded on first use and shared by all streams."""

    def __init__(self, settings: Settings) -> None:
        """Remember the settings; nothing is loaded yet."""
        self._settings = settings
        self._lock = threading.Lock()
        self._embedder: FaceEmbedder | None = None

    def load(self) -> None:
        """Load the model if needed. Never downloads it: that is a setup step."""
        with self._lock:
            if self._embedder is None:
                if not any(self._settings.insightface_model_dir.glob("*.onnx")):
                    raise StreamError("MODELS_MISSING", "The face recognition model is missing")
                self._embedder = FaceEmbedder.from_settings(self._settings)

    def embed_all(self, image_bgr: np.ndarray) -> list[FaceEmbedding]:
        """All faces in the image, largest first (one stream at a time)."""
        self.load()
        with self._lock:
            assert self._embedder is not None  # noqa: S101 - set by load()
            return self._embedder.embed_all(image_bgr)


class CameraFrameProcessor:
    """The real processor: MediaPipe on every frame, InsightFace when asked."""

    def __init__(self, settings: Settings, embedder: SharedEmbedder) -> None:
        """Load the models (slow on first use)."""
        from facekey.core.face_analyzer import FaceAnalyzer  # heavy import

        self._settings = settings
        self._embedder = embedder
        embedder.load()
        try:
            self._analyzer = FaceAnalyzer.from_settings(settings)
        except FileNotFoundError:
            raise StreamError("MODELS_MISSING", "The face landmark model is missing") from None

    def process(self, data: bytes, timestamp: float, *, embed: bool) -> FrameFeatures:
        """Decode, analyze and forget one JPEG frame."""
        image = decode_jpeg(data, self._settings)
        features = self._analyzer.analyze_bgr(image, timestamp)
        if not embed:
            return features
        faces = self._embedder.embed_all(image)
        return dataclasses.replace(
            features,
            embedding=faces[0].embedding if faces else None,
            identity_n_faces=len(faces),
        )

    def close(self) -> None:
        """Release MediaPipe's native resources."""
        self._analyzer.close()
