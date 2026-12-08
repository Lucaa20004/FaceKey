"""Tests for the identity layer.

Math and template logic use synthetic embeddings; the model wrapper is tested with a
fake InsightFace app. Tests marked ``needs_insightface`` run the real ``buffalo_l``
model on InsightFace's bundled sample photos and are skipped if it is not downloaded.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from facekey.config import Settings
from facekey.core import identity
from facekey.core.identity import (
    ALLOWED_MODULES,
    FaceEmbedder,
    FaceEmbedding,
    TemplateBuilder,
    build_template,
    cosine_similarity,
    is_same_person,
    l2_normalize,
    template_consistency,
)

DIM = 512
RNG = np.random.default_rng(42)
SETTINGS = Settings()
needs_insightface = pytest.mark.skipif(
    not any(SETTINGS.insightface_model_dir.glob("*.onnx")),
    reason="InsightFace buffalo_l not downloaded (scripts/download_models.py --insightface)",
)


def random_person() -> np.ndarray:
    """A random unit vector standing in for one person's 'true' face embedding."""
    return l2_normalize(RNG.normal(size=DIM))


def noisy_view(person: np.ndarray, noise: float = 0.5) -> np.ndarray:
    """A new 'photo' of the same person: their vector plus random noise, random length."""
    return (person + RNG.normal(scale=noise / np.sqrt(DIM), size=DIM)) * RNG.uniform(5, 30)


# ----------------------------------------------------------- l2_normalize
def test_l2_normalize_gives_unit_length() -> None:
    """Any non-zero vector becomes length 1 and float32."""
    v = l2_normalize(np.array([3.0, 4.0]))
    assert v.dtype == np.float32
    assert np.allclose(v, [0.6, 0.8])
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_l2_normalize_does_not_modify_input() -> None:
    """The caller's array is left untouched."""
    original = np.array([3.0, 4.0], dtype=np.float32)
    l2_normalize(original)
    assert original.tolist() == [3.0, 4.0]


@pytest.mark.parametrize(
    "bad",
    [np.zeros(4), np.array([1.0, np.nan]), np.array([np.inf, 1.0]), np.ones((2, 2)), np.array([])],
    ids=["zero", "nan", "inf", "2d", "empty"],
)
def test_l2_normalize_rejects_invalid(bad: np.ndarray) -> None:
    """Zero, non-finite, 2-D and empty vectors are rejected."""
    with pytest.raises(ValueError):
        l2_normalize(bad)


# ----------------------------------------------------------- similarity
def test_cosine_similarity_basic_cases() -> None:
    """Identical → 1, opposite → -1, perpendicular → 0."""
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(a, np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_cosine_similarity_ignores_length() -> None:
    """Only the direction matters, not the vector's length."""
    a, b = RNG.normal(size=DIM), RNG.normal(size=DIM)
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(a * 10, b * 0.1), abs=1e-6)


def test_cosine_similarity_rejects_size_mismatch() -> None:
    """Embeddings of different sizes cannot be compared."""
    with pytest.raises(ValueError):
        cosine_similarity(np.ones(3), np.ones(4))


def test_same_person_scores_higher_than_different_person() -> None:
    """Two views of one person are more similar than views of two people."""
    alice, bob = random_person(), random_person()
    same = cosine_similarity(noisy_view(alice), noisy_view(alice))
    different = cosine_similarity(noisy_view(alice), noisy_view(bob))
    assert same > SETTINGS.identity_threshold > different


def test_is_same_person_threshold_is_inclusive() -> None:
    """Reaching the threshold exactly counts as a match."""
    assert is_same_person(0.45, 0.45)
    assert not is_same_person(0.4499, 0.45)


# ----------------------------------------------------------- templates
def test_build_template_is_unit_length_mean_direction() -> None:
    """The template is the normalized mean of normalized embeddings."""
    t = build_template([np.array([1.0, 0.0]), np.array([0.0, 1.0])])
    assert np.allclose(t, [np.sqrt(0.5), np.sqrt(0.5)])


def test_build_template_gives_each_frame_equal_weight() -> None:
    """A frame with a huge raw length does not dominate the template."""
    t = build_template([np.array([1000.0, 0.0]), np.array([0.0, 1.0])])
    assert t[0] == pytest.approx(t[1])


def test_template_is_closer_to_person_than_single_frames() -> None:
    """Averaging many noisy frames gets closer to the person's true vector."""
    person = random_person()
    views = [noisy_view(person, noise=1.0) for _ in range(20)]
    template = build_template(views)
    single = np.mean([cosine_similarity(v, person) for v in views])
    assert cosine_similarity(template, person) > single


def test_build_template_rejects_bad_input() -> None:
    """No embeddings, or embeddings of mixed size, are errors."""
    with pytest.raises(ValueError):
        build_template([])
    with pytest.raises(ValueError):
        build_template([np.ones(3), np.ones(4)])


def test_template_consistency_flags_outlier() -> None:
    """A frame of somebody else has a much lower similarity to the template."""
    alice, bob = random_person(), random_person()
    frames = [noisy_view(alice) for _ in range(9)] + [noisy_view(bob)]
    sims = template_consistency(frames, build_template(frames))
    assert sims.argmin() == 9
    assert sims[9] < SETTINGS.identity_threshold < sims[:9].min()


def test_template_builder_collects_then_builds() -> None:
    """The builder reports progress, ignores extras and only builds when complete."""
    person = random_person()
    builder = TemplateBuilder(3)
    with pytest.raises(ValueError):
        builder.build()
    assert builder.add(noisy_view(person)) is False
    assert builder.add(noisy_view(person)) is False
    assert builder.add(noisy_view(person)) is True
    assert builder.add(noisy_view(person)) is True  # ignored, already complete
    assert builder.count == 3
    assert cosine_similarity(builder.build(), person) > 0.9


def test_template_builder_rejects_zero_target() -> None:
    """A template needs at least one frame."""
    with pytest.raises(ValueError):
        TemplateBuilder(0)


# ----------------------------------------------------------- model wrapper (fake)
class FakeApp:
    """Stands in for InsightFace's FaceAnalysis: returns pre-set faces."""

    def __init__(self, faces: list[SimpleNamespace]) -> None:
        """Remember the faces to return from every get() call."""
        self.faces = faces

    def get(self, image: np.ndarray) -> list[SimpleNamespace]:
        """Return the pre-set faces, whatever the image."""
        return self.faces


def fake_face(x1: float, size: float, embedding: np.ndarray | None) -> SimpleNamespace:
    """A fake InsightFace Face with a square bbox."""
    return SimpleNamespace(
        bbox=np.array([x1, 0.0, x1 + size, size]), det_score=0.9, embedding=embedding
    )


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch):
    """Factory: FaceEmbedder backed by FakeApp; records the load arguments."""
    calls: list[tuple] = []

    def make(faces: list[SimpleNamespace]) -> FaceEmbedder:
        """Build an embedder whose model returns ``faces``."""

        def fake_load(*args: object) -> FakeApp:
            """Record the call and return the fake app."""
            calls.append(args)
            return FakeApp(faces)

        monkeypatch.setattr(identity, "load_face_analysis", fake_load)
        return FaceEmbedder.from_settings(SETTINGS)

    make.calls = calls  # type: ignore[attr-defined]
    return make


def test_embedder_sorts_by_size_and_normalizes(fake_embedder) -> None:
    """Faces come back largest first, with unit-length embeddings."""
    small, big = random_person() * 20, random_person() * 20
    emb = fake_embedder([fake_face(0, 50, small), fake_face(100, 200, big)])
    faces = emb.embed_all(np.zeros((10, 10, 3), np.uint8))
    assert [f.area for f in faces] == [200 * 200, 50 * 50]
    assert np.linalg.norm(faces[0].embedding) == pytest.approx(1.0)
    assert cosine_similarity(faces[0].embedding, big) == pytest.approx(1.0)


def test_embedder_primary_and_no_face(fake_embedder) -> None:
    """embed_primary returns the largest face, or None when there is none."""
    image = np.zeros((10, 10, 3), np.uint8)
    assert fake_embedder([]).embed_primary(image) is None
    big = random_person()
    primary = fake_embedder([fake_face(0, 10, random_person()), fake_face(0, 99, big)])
    assert cosine_similarity(primary.embed_primary(image).embedding, big) == pytest.approx(1.0)


def test_embedder_skips_faces_without_embedding(fake_embedder) -> None:
    """Faces the recognizer did not embed are ignored."""
    emb = fake_embedder([fake_face(0, 99, None), fake_face(0, 10, random_person())])
    assert len(emb.embed_all(np.zeros((10, 10, 3), np.uint8))) == 1


def test_embedder_uses_settings(fake_embedder) -> None:
    """Model name, folder and detector settings come from Settings."""
    fake_embedder([])
    assert fake_embedder.calls[-1] == (
        SETTINGS.insightface_model_name,
        SETTINGS.models_dir,
        SETTINGS.identity_det_size,
        SETTINGS.identity_det_threshold,
    )


def test_only_detection_and_recognition_are_loaded() -> None:
    """No age/gender or other models: FaceKey never infers demographics."""
    assert set(ALLOWED_MODULES) == {"detection", "recognition"}


def test_face_embedding_area_handles_degenerate_box() -> None:
    """An inverted box has zero area instead of a negative one."""
    assert FaceEmbedding(np.ones(2), (10.0, 10.0, 5.0, 5.0), 0.9).area == 0.0


# ----------------------------------------------------------- real model
@pytest.fixture(scope="module")
def real_embedder() -> FaceEmbedder:
    """The real buffalo_l model (loaded once for all real-model tests)."""
    return FaceEmbedder.from_settings(SETTINGS)


def sample_image(name: str) -> np.ndarray:
    """One of the sample photos bundled with the insightface package (BGR)."""
    from insightface.data import get_image

    return get_image(name)


@needs_insightface
def test_real_model_loads_only_allowed_modules(real_embedder: FaceEmbedder) -> None:
    """The age/gender model in buffalo_l is never loaded."""
    assert set(real_embedder._app.models) == set(ALLOWED_MODULES)


@needs_insightface
def test_real_different_people_below_threshold(real_embedder: FaceEmbedder) -> None:
    """In a group photo, every pair of different people is below the threshold."""
    faces = real_embedder.embed_all(sample_image("t1"))
    assert len(faces) >= 2
    for i, a in enumerate(faces):
        for b in faces[i + 1 :]:
            assert cosine_similarity(a.embedding, b.embedding) < SETTINGS.identity_threshold


@needs_insightface
def test_real_same_person_above_threshold(real_embedder: FaceEmbedder) -> None:
    """The same face, mirrored and slightly darker, still matches."""
    # The sample is a tight 112x112 crop; the detector needs some background around it.
    image = cv2.copyMakeBorder(
        sample_image("Tom_Hanks_54745"), 150, 150, 150, 150, cv2.BORDER_CONSTANT
    )
    original = real_embedder.embed_primary(image)
    altered = (image[:, ::-1] * 0.8).astype(np.uint8)
    changed = real_embedder.embed_primary(altered)
    assert original is not None and changed is not None
    assert cosine_similarity(original.embedding, changed.embedding) >= SETTINGS.identity_threshold


@needs_insightface
def test_real_group_photo_finds_small_faces(real_embedder: FaceEmbedder) -> None:
    """InsightFace finds all 6 small, distant faces in the group photo.

    MediaPipe misses these (see test_face_analyzer), so the single-face check must
    also use InsightFace's face count.
    """
    assert len(real_embedder.embed_all(sample_image("t1"))) == 6


@needs_insightface
def test_real_blank_image_has_no_face(real_embedder: FaceEmbedder) -> None:
    """A uniform grey image contains no face."""
    assert real_embedder.embed_primary(np.full((480, 640, 3), 128, np.uint8)) is None
