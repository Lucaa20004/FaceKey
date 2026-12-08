"""Tests for the FrameFeatures dataclass."""

import dataclasses

import pytest

from facekey.core.frame_features import BLENDSHAPE_NAMES, FrameFeatures


def test_blendshape_name_count() -> None:
    """MediaPipe outputs 52 blendshapes."""
    assert len(BLENDSHAPE_NAMES) == 52


def test_face_count_properties() -> None:
    """has_face / has_single_face follow n_faces."""
    none = FrameFeatures(timestamp=0.0, n_faces=0)
    one = FrameFeatures(timestamp=0.0, n_faces=1, blendshapes={"jawOpen": 0.1})
    two = FrameFeatures(timestamp=0.0, n_faces=2, blendshapes={"jawOpen": 0.1})
    assert (none.has_face, none.has_single_face) == (False, False)
    assert (one.has_face, one.has_single_face) == (True, True)
    assert (two.has_face, two.has_single_face) == (True, False)


def test_is_immutable() -> None:
    """Features cannot be changed after creation, including the blendshapes."""
    f = FrameFeatures(timestamp=1.0, n_faces=1, blendshapes={"jawOpen": 0.1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.n_faces = 2  # type: ignore[misc]
    with pytest.raises(TypeError):
        f.blendshapes["jawOpen"] = 0.9  # type: ignore[index]


def test_copies_input_mapping() -> None:
    """Changing the caller's dict later does not change the features."""
    source = {"jawOpen": 0.1}
    f = FrameFeatures(timestamp=1.0, n_faces=1, blendshapes=source)
    source["jawOpen"] = 0.9
    assert f.blendshapes["jawOpen"] == 0.1


def test_rejects_invalid_values() -> None:
    """Negative face counts and blendshapes without a face are errors."""
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=-1)
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=0, blendshapes={"jawOpen": 0.1})
