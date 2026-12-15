"""Tests for the enrollment state machine, with simulated people (no camera)."""

import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.challenge import NotEnoughActionsError
from facekey.core.enrollment import EnrollmentFailure, EnrollmentPhase, EnrollmentSession
from facekey.core.frame_features import BLENDSHAPE_NAMES, FrameFeatures
from facekey.core.verifier import FailureReason
from tests.synthetic import (
    ME,
    NEUTRAL_LEVELS,
    OTHER,
    Person,
    StyledPerson,
    neutral,
    pose,
    simulate_enrollment,
)

SETTINGS = Settings()
START = 100.0
THREE = (ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH)


def enroll(person: Person, actions=THREE, settings: Settings = SETTINGS):
    """Enroll ``person``; returns (last update, all updates)."""
    return simulate_enrollment(EnrollmentSession(actions, settings), person, start=START)


def test_full_enrollment_of_all_actions() -> None:
    """An honest user ends up with a template, a baseline and six 5-rep profiles."""
    last, updates = enroll(StyledPerson(), actions=list(ActionId))
    assert last.phase is EnrollmentPhase.DONE and last.finished
    result = last.result
    assert result is not None
    assert result.identity_template @ ME == pytest.approx(1.0)
    assert set(result.neutral_baseline) == BLENDSHAPE_NAMES
    assert result.neutral_baseline["eyeBlinkLeft"] == pytest.approx(NEUTRAL_LEVELS["eyeBlinkLeft"])
    assert list(result.profiles) == list(ActionId)
    for action, profile in result.profiles.items():
        assert profile.action is action
        assert len(profile.curves) == SETTINGS.enrollment_reps_per_action
        assert SETTINGS.activation_threshold_min <= profile.activation_threshold <= 1.0
        assert profile.reaction_time_s == pytest.approx(0.4, abs=0.15)
    assert sum(u.prompt_started for u in updates) == 6 * SETTINGS.enrollment_reps_per_action


def test_progress_reporting() -> None:
    """Progress counts frames, then repetitions, and prompts show the instruction."""
    _, updates = enroll(StyledPerson())
    identity = [u for u in updates if u.phase is EnrollmentPhase.IDENTITY]
    assert identity[0].required == SETTINGS.enrollment_identity_frames
    assert all(u.action is None for u in identity)
    prompts = [u for u in updates if u.prompt_started]
    assert [u.completed for u in prompts] == [0, 1, 2, 3, 4] * 3
    assert prompts[0].message == "Smile" and prompts[5].message == "Frown"


def test_duplicates_and_strings_are_accepted() -> None:
    """Enabled actions may be ids or strings; duplicates count once."""
    session = EnrollmentSession(["FROWN", "SMILE", ActionId.SMILE, "OPEN_MOUTH"], SETTINGS)
    assert session.actions == THREE


def test_too_few_actions_rejected() -> None:
    """Fewer actions than a challenge needs (also after removing duplicates)."""
    with pytest.raises(NotEnoughActionsError):
        EnrollmentSession([ActionId.SMILE, ActionId.FROWN, ActionId.FROWN], SETTINGS)


# ============================================================ identity phase
def test_identity_needs_neutral_single_face_frames() -> None:
    """Expressions, second faces and empty frames never count towards the template."""
    session = EnrollmentSession(THREE, SETTINGS)
    frames = [
        FrameFeatures(START, 1, pose("SMILE"), ME, 1),
        FrameFeatures(START + 0.1, 2, neutral(), ME, 2),
        FrameFeatures(START + 0.2, 1, neutral(), ME, 2),  # only InsightFace sees the second
        FrameFeatures(START + 0.3, 0),
        FrameFeatures(START + 0.4, 1, neutral()),  # no embedding on this frame
    ]
    assert [session.process(f).completed for f in frames] == [0] * len(frames)
    assert session.process(FrameFeatures(START + 0.5, 1, neutral(), ME, 1)).completed == 1


def test_identity_never_mixes_two_people() -> None:
    """If somebody else appears during the capture it restarts with one person only."""
    person = StyledPerson(identity_every=1, embedding_at=lambda t: ME if t < START + 1 else OTHER)
    last, _ = enroll(person)
    assert last.result is not None
    assert last.result.identity_template @ OTHER == pytest.approx(1.0)


def test_identity_timeout() -> None:
    """A face that is never neutral ends with a clear failure."""
    last, _ = enroll(Person(face_at=lambda t: pose("SMILE")))
    assert last.phase is EnrollmentPhase.FAILED
    assert last.failure is EnrollmentFailure.IDENTITY_TIMEOUT
    assert last.result is None


# ============================================================== action phase
def test_failed_repetition_is_repeated() -> None:
    """One wrong movement is reported, not stored, and does not end the enrollment."""
    calls: list[float] = []

    class ClumsyPerson(StyledPerson):
        """Does the wrong action on the very first prompt."""

        def blendshapes(self, t, prompt_t, action):
            """Frown instead of smiling, once."""
            if prompt_t is not None and (not calls or calls[0] == prompt_t):
                calls[:] = [prompt_t]
                action = "FROWN"
            return super().blendshapes(t, prompt_t, action)

    last, updates = enroll(ClumsyPerson())
    assert last.result is not None
    assert [u.rep_failure for u in updates if u.rep_failure] == [FailureReason.WRONG_ACTION]
    assert all(len(p.curves) == 5 for p in last.result.profiles.values())


def test_impossible_action_ends_enrollment() -> None:
    """Repeated failures stop the enrollment and name the action to disable."""
    person = StyledPerson(perform=lambda a: neutral() if a == "FROWN" else pose(a))
    last, updates = enroll(person)
    assert last.failure is EnrollmentFailure.TOO_MANY_RETRIES
    assert last.action is ActionId.FROWN
    assert last.result is None
    failures = [u for u in updates if u.rep_failure]
    assert len(failures) == SETTINGS.enrollment_max_failed_reps


def test_someone_else_cannot_do_the_actions() -> None:
    """After the identity capture, another person's repetitions are all rejected."""
    switch = START + 10.0  # capture (20 embeddings at 3/s) is over after about 6.4 s
    last, updates = enroll(StyledPerson(embedding_at=lambda t: ME if t < switch else OTHER))
    assert last.failure is EnrollmentFailure.TOO_MANY_RETRIES
    assert updates[-1].rep_failure is FailureReason.IDENTITY_MISMATCH


def test_finished_session_ignores_frames_and_time_order_is_checked() -> None:
    """The final update is frozen; going back in time is a caller bug."""
    session = EnrollmentSession(THREE, SETTINGS)
    last, _ = simulate_enrollment(session, StyledPerson(), start=START)
    assert session.process(FrameFeatures(START + 999.0, 1, neutral())) is last
    fresh = EnrollmentSession(THREE, SETTINGS)
    fresh.process(FrameFeatures(START, 1, neutral()))
    with pytest.raises(ValueError):
        fresh.process(FrameFeatures(START - 1.0, 1, neutral()))


def test_result_contains_numbers_only() -> None:
    """Privacy: nothing image-like is kept, only vectors and scalars."""
    last, _ = enroll(StyledPerson())
    assert last.result is not None
    assert np.asarray(last.result.identity_template).ndim == 1
    for profile in last.result.profiles.values():
        assert all(isinstance(v, float) for c in profile.curves for v in c.values)
