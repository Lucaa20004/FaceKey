"""MediaPipe Face Landmarker wrapper: image in, :class:`FrameFeatures` out.

Runs the Face Landmarker (Tasks API) in VIDEO mode, which tracks the face across
frames and therefore needs strictly increasing timestamps. The image is only read,
never stored: the caller should drop it once :meth:`FaceAnalyzer.analyze` returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from facekey.config import Settings
from facekey.core.frame_features import FrameFeatures


def landmarks_area(landmarks: Sequence[Any]) -> float:
    """Area of the bounding box around one face's normalized landmarks (0..1 units)."""
    if not landmarks:
        return 0.0
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def select_primary_face(face_landmarks: Sequence[Sequence[Any]]) -> int | None:
    """Index of the largest (closest) face, or ``None`` if there are no faces."""
    if not face_landmarks:
        return None
    areas = [landmarks_area(face) for face in face_landmarks]
    return max(range(len(areas)), key=areas.__getitem__)


def features_from_result(result: Any, timestamp: float) -> FrameFeatures:
    """Convert a MediaPipe ``FaceLandmarkerResult`` into :class:`FrameFeatures`.

    Only the primary face's blendshapes are kept; other faces are only counted.
    """
    n_faces = len(result.face_landmarks)
    primary = select_primary_face(result.face_landmarks)
    if primary is None:
        return FrameFeatures(timestamp=timestamp, n_faces=0)
    blendshapes = {c.category_name: float(c.score) for c in result.face_blendshapes[primary]}
    return FrameFeatures(timestamp=timestamp, n_faces=n_faces, blendshapes=blendshapes)


def validate_image(image: np.ndarray) -> np.ndarray:
    """Check the image is an HxWx3 uint8 array and return it C-contiguous."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an HxWx3 array")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    return np.ascontiguousarray(image)


class FaceAnalyzer:
    """Stateful MediaPipe Face Landmarker in VIDEO mode (one instance per video stream).

    Use as a context manager so the native resources are released::

        with FaceAnalyzer.from_settings(settings) as analyzer:
            features = analyzer.analyze(rgb_image, time.monotonic())
    """

    def __init__(
        self,
        model_path: Path,
        *,
        max_faces: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Load the ``face_landmarker.task`` model and create the landmarker."""
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                "Run: uv run python scripts/download_models.py"
            )
        options = vision.FaceLandmarkerOptions(
            # Load from bytes: avoids MediaPipe path issues on Windows.
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    @classmethod
    def from_settings(cls, settings: Settings) -> FaceAnalyzer:
        """Create an analyzer configured from :class:`Settings`."""
        return cls(
            settings.face_landmarker_path,
            max_faces=settings.face_max_faces,
            min_detection_confidence=settings.face_min_detection_confidence,
            min_presence_confidence=settings.face_min_presence_confidence,
            min_tracking_confidence=settings.face_min_tracking_confidence,
        )

    def _next_timestamp_ms(self, timestamp: float) -> int:
        """Convert seconds to ms, forcing strictly increasing values (VIDEO mode rule)."""
        ms = max(round(timestamp * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ms
        return ms

    def analyze(self, image_rgb: np.ndarray, timestamp: float) -> FrameFeatures:
        """Detect faces in an RGB image and return the frame's features.

        Args:
            image_rgb: HxWx3 uint8 RGB image (not BGR; see :meth:`analyze_bgr`).
            timestamp: Capture time in seconds from a monotonic clock.
        """
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=validate_image(image_rgb))
        result = self._landmarker.detect_for_video(image, self._next_timestamp_ms(timestamp))
        return features_from_result(result, timestamp)

    def analyze_bgr(self, image_bgr: np.ndarray, timestamp: float) -> FrameFeatures:
        """Same as :meth:`analyze` for OpenCV's BGR images."""
        return self.analyze(validate_image(image_bgr)[..., ::-1], timestamp)

    def close(self) -> None:
        """Release the native MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self) -> FaceAnalyzer:
        """Enter the context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the analyzer when leaving the ``with`` block."""
        self.close()
