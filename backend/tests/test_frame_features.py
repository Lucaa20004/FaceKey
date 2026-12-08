"""Tests for the FrameFeatures dataclass."""

import dataclasses

import numpy as np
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


def test_embedding_is_copied_and_read_only() -> None:
    """The embedding is stored as a private, read-only float32 copy."""
    source = np.array([0.6, 0.8])
    f = FrameFeatures(timestamp=0.0, n_faces=1, blendshapes={"jawOpen": 0.1}, embedding=source)
    source[0] = 99.0
    assert f.embedding is not None
    assert f.embedding.dtype == np.float32
    assert f.embedding[0] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        f.embedding[0] = 1.0


def test_embedding_validation() -> None:
    """Embeddings need a face and must be a non-empty 1-D vector."""
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=0, embedding=np.ones(4))
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=1, embedding=np.ones((2, 2)))
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=1, embedding=np.array([]))


def test_embedding_can_be_added_with_replace() -> None:
    """The identity layer can attach an embedding to existing features."""
    f = FrameFeatures(timestamp=1.0, n_faces=1, blendshapes={"jawOpen": 0.3})
    g = dataclasses.replace(f, embedding=np.ones(3))
    assert g.embedding is not None and g.blendshapes["jawOpen"] == 0.3
    assert f.embedding is None


def test_face_count_uses_max_of_both_detectors() -> None:
    """A face only InsightFace sees still counts (MediaPipe misses distant faces)."""
    f = FrameFeatures(timestamp=0.0, n_faces=1, blendshapes={"jawOpen": 0.1}, identity_n_faces=2)
    assert f.face_count == 2 and not f.has_single_face
    g = FrameFeatures(timestamp=0.0, n_faces=0, embedding=np.ones(3), identity_n_faces=1)
    assert g.face_count == 1 and g.has_face
    with pytest.raises(ValueError):
        FrameFeatures(timestamp=0.0, n_faces=1, identity_n_faces=-1)
