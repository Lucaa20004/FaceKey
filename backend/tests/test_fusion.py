"""Tests for the final decision, including enroll → challenge → decide end to end."""

import dataclasses

import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.challenge import generate_challenge
from facekey.core.enrollment import EnrollmentResult, EnrollmentSession
from facekey.core.fusion import Decision, DenialReason, decide, fuse, similarity_to_score
from facekey.core.identity import l2_normalize
from facekey.core.signature import activation_thresholds
from facekey.core.verifier import ChallengeVerifier, FailureReason, VerifierResult
from tests.synthetic import (
    ME,
    OTHER,
    SeededRandom,
    StyledPerson,
    neutral,
    simulate,
    simulate_enrollment,
)

SETTINGS = Settings()
START = 100.0


@pytest.fixture(scope="module")
def enrolled() -> EnrollmentResult:
    """The enrolled user: the default style, with small natural variation."""
    session = EnrollmentSession(list(ActionId), Settings(_env_file=None), SeededRandom(1))
    last, _ = simulate_enrollment(session, StyledPerson(seed=1), start=START)
    assert last.result is not None
    return last.result


def attempt(person: StyledPerson, user: EnrollmentResult) -> tuple[VerifierResult, Decision]:
    """One full authentication attempt; the person's seed also picks the challenge."""
    challenge = generate_challenge(list(user.profiles), SETTINGS, START, SeededRandom(person.seed))
    verifier = ChallengeVerifier(
        challenge, SETTINGS, user.identity_template, activation_thresholds(user.profiles)
    )
    result, _ = simulate(verifier, person, start=START)
    return result, decide(result, user.profiles, SETTINGS)


def embedding_with_similarity(similarity: float) -> np.ndarray:
    """A unit vector whose cosine similarity to ME is ``similarity``."""
    return l2_normalize(similarity * ME + np.sqrt(1 - similarity**2) * OTHER)


# ================================================================== scoring
def test_similarity_scale() -> None:
    """The identity threshold maps to 0.5, the full similarity (and above) to 1."""
    threshold, full = SETTINGS.identity_threshold, SETTINGS.identity_full_similarity
    assert similarity_to_score(threshold, SETTINGS) == pytest.approx(0.5)
    assert similarity_to_score((threshold + full) / 2, SETTINGS) == pytest.approx(0.75)
    assert similarity_to_score(full, SETTINGS) == pytest.approx(1.0)
    assert similarity_to_score(0.99, SETTINGS) == 1.0
    assert similarity_to_score(-1.0, SETTINGS) == 0.0


def test_fuse_uses_configured_weights() -> None:
    """Defaults are 0.6 / 0.4 and can be changed."""
    assert fuse(1.0, 0.0, SETTINGS) == pytest.approx(0.6)
    assert fuse(0.0, 1.0, SETTINGS) == pytest.approx(0.4)
    even = Settings(fusion_weight_identity=0.5, fusion_weight_signature=0.5)
    assert fuse(0.8, 0.4, even) == pytest.approx(0.6)


# ================================================================ hard gate
def test_failed_challenge_is_always_denied(enrolled: EnrollmentResult) -> None:
    """Perfect identity and signature cannot make up for a failed challenge."""
    result, good = attempt(StyledPerson(seed=2), enrolled)
    assert good.accepted
    failed = dataclasses.replace(result, passed=False, reason=FailureReason.WRONG_ACTION)
    decision = decide(failed, enrolled.profiles, SETTINGS)
    assert not decision.accepted
    assert decision.reason is DenialReason.CHALLENGE_FAILED
    assert decision.challenge_failure is FailureReason.WRONG_ACTION
    assert decision.fused_score is None


def test_incomplete_passed_results_never_accept(enrolled: EnrollmentResult) -> None:
    """A 'passed' result without steps, identity checks or profiles is an error."""
    result, _ = attempt(StyledPerson(seed=2), enrolled)
    with pytest.raises(ValueError):
        decide(dataclasses.replace(result, steps=()), enrolled.profiles, SETTINGS)
    with pytest.raises(ValueError):
        decide(dataclasses.replace(result, identity_similarities=()), enrolled.profiles, SETTINGS)
    with pytest.raises(ValueError):
        decide(result, {}, SETTINGS)


# =============================================================== end to end
@pytest.mark.parametrize("seed", range(2, 22))
def test_enrolled_user_is_accepted(seed: int, enrolled: EnrollmentResult) -> None:
    """The user, with natural variation, passes random challenges and the fusion."""
    result, decision = attempt(StyledPerson(seed=seed), enrolled)
    assert result.passed, result
    assert decision.accepted, decision
    assert len(decision.step_scores) == SETTINGS.challenge_length
    assert decision.signature_score == pytest.approx(np.mean(decision.step_scores))


@pytest.mark.parametrize("seed", range(10))
def test_different_movement_style_is_denied(seed: int, enrolled: EnrollmentResult) -> None:
    """Right face, right actions, but much slower movements than enrolled: low score."""
    impostor = StyledPerson(seed=seed, rise_s=0.6, hold_s=1.2, fall_s=0.8)
    result, decision = attempt(impostor, enrolled)
    assert result.passed, result
    assert not decision.accepted, decision
    assert decision.reason is DenialReason.LOW_SCORE


def test_borderline_identity_lowers_the_score(enrolled: EnrollmentResult) -> None:
    """Barely reaching the identity threshold is not enough, even with the right style."""
    face = embedding_with_similarity(SETTINGS.identity_threshold + 0.01)
    result, decision = attempt(StyledPerson(seed=3, embedding_at=lambda t: face), enrolled)
    assert result.passed, result
    assert decision.identity_score == pytest.approx(0.52, abs=0.01)
    assert decision.fused_score is not None
    _, strong = attempt(StyledPerson(seed=3), enrolled)
    assert strong.fused_score is not None and decision.fused_score < strong.fused_score - 0.2


def test_photo_is_denied(enrolled: EnrollmentResult) -> None:
    """A photo of the right person fails at the gate."""
    _, decision = attempt(StyledPerson(face_at=lambda t: neutral()), enrolled)
    assert decision.reason is DenialReason.CHALLENGE_FAILED
