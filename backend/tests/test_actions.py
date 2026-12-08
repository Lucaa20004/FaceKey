"""Tests for action scoring, conflicts and the specificity check."""

import pytest

from facekey.config import Settings
from facekey.core.actions import (
    ACTIONS,
    SCORE_RANGES,
    ActionId,
    ScoreRange,
    bs,
    is_specific,
    max_conflict,
    score_action,
    score_all,
)
from facekey.core.frame_features import BLENDSHAPE_NAMES
from tests.synthetic import ACTION_POSES, neutral, pose

SETTINGS = Settings()
ALL = list(ActionId)


# ------------------------------------------------------------------ structure
def test_six_actions_defined() -> None:
    """Exactly the six actions from the spec exist, each with a score range."""
    assert set(ACTIONS) == set(ActionId)
    assert len(ACTIONS) == 6
    assert set(SCORE_RANGES) == set(ActionId)


@pytest.mark.parametrize("action", ALL)
def test_definition_is_consistent(action: ActionId) -> None:
    """Ids match, blendshape names are real and no action conflicts with itself."""
    d = ACTIONS[action]
    assert d.id is action
    assert d.instruction
    assert set(d.blendshapes) <= BLENDSHAPE_NAMES
    assert action not in d.conflicts
    assert d.conflicts <= set(ActionId)


def test_no_emotion_words_in_instructions() -> None:
    """Instructions describe movements, never emotions (core design rule)."""
    emotion_words = {"happy", "sad", "angry", "surprised", "fear", "disgust", "emotion"}
    for d in ACTIONS.values():
        assert not emotion_words & set(d.instruction.lower().split())


# ------------------------------------------------------------------ helpers
def test_score_range_normalize_clips() -> None:
    """Values map linearly between floor and ceiling and are clipped to 0..1."""
    r = ScoreRange(0.2, 0.6)
    assert r.normalize(0.0) == 0.0
    assert r.normalize(0.2) == 0.0
    assert r.normalize(0.4) == pytest.approx(0.5)
    assert r.normalize(0.6) == 1.0
    assert r.normalize(5.0) == 1.0


def test_score_range_rejects_inverted() -> None:
    """A ceiling below the floor is a configuration error."""
    with pytest.raises(ValueError):
        ScoreRange(0.5, 0.5)


def test_bs_clips_and_defaults() -> None:
    """Missing blendshapes read as 0; out-of-range values are clipped."""
    assert bs({}, "jawOpen") == 0.0
    assert bs({"jawOpen": 1.7}, "jawOpen") == 1.0
    assert bs({"jawOpen": -0.2}, "jawOpen") == 0.0


# ------------------------------------------------------------------ scoring
def test_neutral_face_scores_low() -> None:
    """At rest every action is below the neutral level."""
    for action, score in score_all(neutral()).items():
        assert score < SETTINGS.neutral_max_activation, action


def test_empty_blendshapes_score_zero() -> None:
    """No face data means no activation."""
    assert all(score == 0.0 for score in score_all({}).values())


@pytest.mark.parametrize("action", ALL)
def test_each_pose_activates_its_action(action: ActionId) -> None:
    """A clear pose scores high on its own action."""
    assert score_action(action, pose(action.value)) >= 0.8


@pytest.mark.parametrize("action", ALL)
def test_each_pose_passes_specificity(action: ActionId) -> None:
    """A clear pose keeps all conflicting actions below the specificity limit."""
    scores = score_all(pose(action.value))
    assert is_specific(action, scores, SETTINGS.specificity_max_conflict), scores


@pytest.mark.parametrize("action", ALL)
def test_all_faces_at_once_fails_specificity(action: ActionId) -> None:
    """'Doing every face at once' is caught for every action."""
    everything = pose(*ACTION_POSES)
    scores = score_all(everything)
    assert not is_specific(action, scores, SETTINGS.specificity_max_conflict), scores


def test_scores_are_bounded() -> None:
    """Scores stay in 0..1 even for extreme inputs."""
    extreme = {name: 5.0 for name in BLENDSHAPE_NAMES}
    for score in score_all(extreme).values():
        assert 0.0 <= score <= 1.0


@pytest.mark.parametrize(
    ("left", "right"),
    [(0.7, 0.05), (0.05, 0.7)],
    ids=["left-side", "right-side"],
)
def test_half_smile_works_on_either_side(left: float, right: float) -> None:
    """HALF_SMILE does not depend on left/right (camera mirroring safe)."""
    b = neutral(mouthSmileLeft=left, mouthSmileRight=right)
    assert score_action(ActionId.HALF_SMILE, b) >= 0.8
    assert score_action(ActionId.SMILE, b) < SETTINGS.neutral_max_activation


def test_full_smile_is_not_half_smile() -> None:
    """A symmetric smile does not count as a half smile."""
    assert score_action(ActionId.HALF_SMILE, pose("SMILE")) < SETTINGS.neutral_max_activation


def test_wink_is_not_close_eyes() -> None:
    """Closing only one eye is not enough for CLOSE_EYES."""
    b = neutral(eyeBlinkLeft=0.95, eyeBlinkRight=0.1)
    assert score_action(ActionId.CLOSE_EYES, b) == 0.0


def test_score_increases_with_intensity() -> None:
    """Scores are monotonic in the underlying blendshape (needed for curves later)."""
    values = [score_action(ActionId.OPEN_MOUTH, neutral(jawOpen=v)) for v in (0.1, 0.3, 0.5)]
    assert values == sorted(values)
    assert values[0] < values[-1]


# ------------------------------------------------------------------ conflicts
def test_max_conflict_uses_only_conflicting_actions() -> None:
    """Non-conflicting actions are ignored by max_conflict."""
    scores = {a: 0.0 for a in ActionId}
    scores[ActionId.CLOSE_EYES] = 1.0  # not a conflict of SMILE (Duchenne smile)
    assert max_conflict(ActionId.SMILE, scores) == 0.0
    scores[ActionId.FROWN] = 0.7
    assert max_conflict(ActionId.SMILE, scores) == 0.7


def test_is_specific_threshold_is_strict() -> None:
    """A conflict exactly at the limit fails."""
    scores = {a: 0.0 for a in ActionId}
    scores[ActionId.FROWN] = 0.4
    assert not is_specific(ActionId.SMILE, scores, 0.4)
    assert is_specific(ActionId.SMILE, scores, 0.41)
