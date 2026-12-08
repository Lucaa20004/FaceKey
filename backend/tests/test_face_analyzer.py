"""Tests for the MediaPipe wrapper.

Conversion logic is tested with fake MediaPipe results. Tests that need the real
model are skipped when ``backend/models/face_landmarker.task`` is missing.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.face_analyzer import (
    FaceAnalyzer,
    features_from_result,
    landmarks_area,
    select_primary_face,
    validate_image,
)

MODEL_PATH = Settings().face_landmarker_path
needs_model = pytest.mark.skipif(not MODEL_PATH.is_file(), reason="model not downloaded")


def fake_face(x0: float, y0: float, size: float) -> list[SimpleNamespace]:
    """Fake landmarks forming a square face of the given size."""
    return [
        SimpleNamespace(x=x0, y=y0),
        SimpleNamespace(x=x0 + size, y=y0 + size),
        SimpleNamespace(x=x0 + size / 2, y=y0 + size / 2),
    ]


def fake_blendshapes(jaw_open: float) -> list[SimpleNamespace]:
    """Fake MediaPipe blendshape categories."""
    return [
        SimpleNamespace(category_name="jawOpen", score=jaw_open),
        SimpleNamespace(category_name="browInnerUp", score=0.1),
    ]


# ------------------------------------------------------------- pure helpers
def test_landmarks_area() -> None:
    """Bounding-box area of a face; empty landmarks give zero."""
    assert landmarks_area(fake_face(0.1, 0.1, 0.5)) == pytest.approx(0.25)
    assert landmarks_area([]) == 0.0


def test_select_primary_face_picks_largest() -> None:
    """The biggest (closest) face is the primary one."""
    faces = [fake_face(0.0, 0.0, 0.1), fake_face(0.3, 0.3, 0.5), fake_face(0.8, 0.8, 0.2)]
    assert select_primary_face(faces) == 1
    assert select_primary_face([]) is None


def test_features_from_result_no_face() -> None:
    """No detected face gives n_faces=0 and no blendshapes."""
    f = features_from_result(SimpleNamespace(face_landmarks=[], face_blendshapes=[]), 1.5)
    assert (f.timestamp, f.n_faces, dict(f.blendshapes)) == (1.5, 0, {})


def test_features_from_result_uses_primary_face() -> None:
    """With two faces, both are counted but only the largest face's blendshapes are kept."""
    result = SimpleNamespace(
        face_landmarks=[fake_face(0.0, 0.0, 0.1), fake_face(0.3, 0.3, 0.5)],
        face_blendshapes=[fake_blendshapes(0.9), fake_blendshapes(0.2)],
    )
    f = features_from_result(result, 2.0)
    assert f.n_faces == 2
    assert f.blendshapes["jawOpen"] == pytest.approx(0.2)


def test_validate_image() -> None:
    """Only HxWx3 uint8 images are accepted."""
    ok = np.zeros((4, 4, 3), np.uint8)
    assert validate_image(ok[:, ::-1]).flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError):
        validate_image(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError):
        validate_image(np.zeros((4, 4, 3), np.float32))


def test_timestamps_forced_strictly_increasing() -> None:
    """VIDEO mode needs increasing ms timestamps, even if the clock repeats or jumps back."""
    analyzer = object.__new__(FaceAnalyzer)  # skip model loading
    analyzer._last_timestamp_ms = -1
    stamps = [analyzer._next_timestamp_ms(t) for t in (1.0, 1.0, 0.5, 2.0)]
    assert stamps == [1000, 1001, 1002, 2000]


def test_missing_model_raises_helpful_error(tmp_path: Path) -> None:
    """A missing model file tells the user how to download it."""
    with pytest.raises(FileNotFoundError, match="download_models"):
        FaceAnalyzer(tmp_path / "missing.task")


# ------------------------------------------------------------- real model
@needs_model
def test_blank_image_has_no_face() -> None:
    """The real model finds no face in a uniform grey image."""
    image = np.full((480, 640, 3), 128, np.uint8)
    with FaceAnalyzer.from_settings(Settings()) as analyzer:
        first = analyzer.analyze(image, time.monotonic())
        second = analyzer.analyze_bgr(image, time.monotonic())
    assert first.n_faces == 0 and second.n_faces == 0
    assert not first.blendshapes


def two_near_faces() -> np.ndarray:
    """Two faces from InsightFace's group photo, enlarged as if close to the camera."""
    from insightface.data import get_image

    group = get_image("t1")
    # Pixel boxes (x1, y1, x2, y2) of two faces in t1.jpg, with a margin around them.
    crops = [group[200:480, 400:640], group[80:330, 200:440]]
    return np.hstack([cv2.resize(c, (320, 400)) for c in crops])


@needs_model
def test_real_two_near_faces_are_counted() -> None:
    """Two people close to the camera are both counted (second face detection)."""
    with FaceAnalyzer.from_settings(Settings()) as analyzer:
        features = analyzer.analyze_bgr(two_near_faces(), time.monotonic())
    assert features.n_faces == 2
    assert not features.has_single_face


@needs_model
def test_real_small_distant_faces_are_missed() -> None:
    """Known limitation: MediaPipe misses small faces far from the camera.

    Documents why the verifier must also use InsightFace's face count. If a future
    MediaPipe version starts finding them, this test fails and the note can be revisited.
    """
    from insightface.data import get_image

    with FaceAnalyzer.from_settings(Settings()) as analyzer:
        assert analyzer.analyze_bgr(get_image("t1"), time.monotonic()).n_faces == 0
