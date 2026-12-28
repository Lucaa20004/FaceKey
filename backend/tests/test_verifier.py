"""Tests for the challenge verifier, with simulated people and attacks (no camera).

Each test builds a fixed challenge, simulates a person (honest user or attacker) at
15 fps and checks the verifier's verdict and failure reason.
"""

import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.challenge import Challenge, ChallengeStep, generate_challenge
from facekey.core.frame_features import FrameFeatures
from facekey.core.verifier import (
    ChallengeVerifier,
    FailureReason,
    VerifierState,
)
from tests.synthetic import ME, OTHER, Person, neutral, pose, simulate

SETTINGS = Settings()
START = 100.0
ACTIONS = (ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH)


def make_challenge(
    actions: tuple[ActionId, ...] = ACTIONS,
    delay: float = 0.5,
    expiry: float = 30.0,
    window: float | None = 1.5,
) -> Challenge:
    """A fixed (non-random) challenge starting at START (1.5 s window unless given)."""
    steps = tuple(ChallengeStep(a, prompt_delay_s=delay, window_s=window) for a in actions)
    return Challenge("test-nonce", steps, created_at=START, expires_at=START + expiry)


def verifier(challenge: Challenge | None = None, template=ME, **kwargs) -> ChallengeVerifier:
    """A verifier for the fixed challenge, with ME as the enrolled identity."""
    return ChallengeVerifier(challenge or make_challenge(), SETTINGS, template, **kwargs)


def run(person: Person, **kwargs):
    """Simulate ``person`` against a fresh verifier; returns (result, updates)."""
    sim_kwargs = {k: kwargs.pop(k) for k in ("skip",) if k in kwargs}
    return simulate(verifier(**kwargs), person, start=START, **sim_kwargs)


# =============================================================== honest user
def test_honest_user_passes() -> None:
    """A user who relaxes, reacts normally and performs each action passes."""
    result, _ = run(Person())
    assert result.passed, result
    assert result.reason is None
    assert [s.action for s in result.steps] == list(ACTIONS)


def test_honest_user_timing_and_measurements() -> None:
    """Reaction times, curves, identity checks and total time are recorded."""
    result, _ = run(Person(reaction_s=0.4))
    for step in result.steps:
        assert step.reaction_time_s == pytest.approx(0.4, abs=1 / 15 + 1e-6)
        assert step.peak_score >= SETTINGS.activation_threshold_min
        assert step.curve[0][0] == pytest.approx(0.0)
        assert step.max_conflict < SETTINGS.specificity_max_conflict
    assert len(result.identity_similarities) > 5
    assert min(result.identity_similarities) == pytest.approx(1.0)
    assert 3.0 < result.duration_s < 9.0  # MVP target: about 5-8 s
    assert result.nonce == "test-nonce"


def test_prompts_and_messages() -> None:
    """Exactly one prompt per step; during an action the step's instruction is shown."""
    _, updates = run(Person())
    prompts = [u for u in updates if u.prompt_started]
    assert [u.message for u in prompts] == ["Smile", "Frown", "Open your mouth"]
    assert updates[0].state in (VerifierState.IDENTIFYING, VerifierState.WAIT_NEUTRAL)
    assert all(u.message == "Relax your face" for u in updates if u.state == "WAIT_NEUTRAL")
    assert updates[-1].state is VerifierState.PASSED
    assert updates[-1].step_index == updates[-1].n_steps == 3


def test_slow_but_in_window_passes() -> None:
    """A slow reaction that still reaches the threshold inside the window passes."""
    result, _ = run(Person(reaction_s=1.2))
    assert result.passed, result


def test_brief_face_loss_is_tolerated() -> None:
    """Losing the face for a few frames (detection hiccup) does not fail."""
    person = Person(n_faces_at=lambda t: 0 if START + 2.0 <= t < START + 2.3 else 1)
    result, _ = run(person)
    assert result.passed, result


def test_moving_during_delay_restarts_wait() -> None:
    """A twitch before the prompt sends the user back to 'relax', then still passes."""
    twitch = (START + 0.4, START + 0.5)  # during the first step's random delay
    person = Person(face_at=lambda t: pose("FROWN") if twitch[0] <= t < twitch[1] else None)
    result, updates = run(person)
    assert result.passed, result
    states = [u.state for u in updates]
    first_delay = states.index(VerifierState.DELAY)
    assert VerifierState.WAIT_NEUTRAL in states[first_delay:]


def test_without_template_identity_is_skipped() -> None:
    """With no template (experiments only), no embeddings are needed."""
    result, _ = run(Person(identity_every=None), template=None)
    assert result.passed, result
    assert result.identity_similarities == ()


# =============================================================== attacks
def test_photo_no_movement_fails() -> None:
    """A printed photo never moves: the first action times out."""
    result, _ = run(Person(face_at=lambda t: neutral()))
    assert not result.passed
    assert result.reason is FailureReason.TIMEOUT


def test_photo_with_expression_never_neutral_fails() -> None:
    """A photo frozen mid-smile never shows a neutral face."""
    result, _ = run(Person(face_at=lambda t: pose("SMILE")))
    assert result.reason is FailureReason.NO_NEUTRAL


def test_wrong_order_fails() -> None:
    """Doing the next step's action instead of the requested one fails."""
    order = {a.value: ACTIONS[(i + 1) % 3].value for i, a in enumerate(ACTIONS)}
    result, _ = run(Person(perform=lambda action: pose(order[action])))
    assert result.reason is FailureReason.WRONG_ACTION
    assert result.steps == ()


def test_all_actions_at_once_fails() -> None:
    """'Doing every face at once' is caught by the specificity check."""
    everything = pose("SMILE", "RAISE_EYEBROWS", "FROWN", "OPEN_MOUTH", "CLOSE_EYES")
    result, _ = run(Person(perform=lambda action: everything))
    assert result.reason is FailureReason.NOT_SPECIFIC


def test_video_replay_of_old_challenge_fails() -> None:
    """A recording of a previous challenge (other order, fixed timing) does not pass."""
    recorded = [(1.0, "OPEN_MOUTH"), (2.6, "SMILE"), (4.2, "FROWN")]  # seconds from start

    def replay(t: float) -> dict:
        """The recorded video's face at time t."""
        for offset, action in recorded:
            if START + offset <= t < START + offset + 0.6:
                return pose(action)
        return neutral()

    result, _ = run(Person(face_at=replay))
    assert not result.passed
    assert result.reason in {
        FailureReason.WRONG_ACTION,
        FailureReason.TIMEOUT,
        FailureReason.TOO_FAST,
    }


def test_timeout_fails() -> None:
    """Reacting after the window has closed fails."""
    result, _ = run(Person(reaction_s=2.0))
    assert result.reason is FailureReason.TIMEOUT


def test_too_fast_reaction_fails() -> None:
    """Movement starting immediately after the prompt is implausible (pre-timed video)."""
    result, _ = run(Person(reaction_s=0.0))
    assert result.reason is FailureReason.TOO_FAST


def test_one_frame_spike_is_not_enough() -> None:
    """A single-frame spike above threshold does not complete a step."""
    result, _ = run(Person(hold_s=0.05))
    assert result.reason is FailureReason.TIMEOUT


def test_second_face_fails() -> None:
    """A second face appearing mid-challenge fails immediately."""
    result, _ = run(Person(n_faces_at=lambda t: 2 if t >= START + 2.0 else 1))
    assert result.reason is FailureReason.MULTIPLE_FACES


def test_distant_second_face_seen_only_by_insightface_fails() -> None:
    """A small face in the background that only InsightFace detects still fails."""
    person = Person(identity_faces_at=lambda t: 2 if t >= START + 2.0 else 1)
    result, _ = run(person)
    assert result.reason is FailureReason.MULTIPLE_FACES


def test_identity_changes_mid_challenge_fails() -> None:
    """Someone else taking over halfway is caught by the periodic identity check."""
    result, _ = run(Person(embedding_at=lambda t: OTHER if t >= START + 2.0 else ME))
    assert result.reason is FailureReason.IDENTITY_MISMATCH
    assert len(result.steps) < 3


def test_wrong_person_from_start_fails() -> None:
    """A different person never gets past identification."""
    result, updates = run(Person(embedding_at=lambda t: OTHER))
    assert result.reason is FailureReason.IDENTITY_MISMATCH
    assert not any(u.prompt_started for u in updates)


def test_missing_identity_checks_fail() -> None:
    """If the caller stops supplying embeddings, the challenge fails."""
    result, _ = run(Person(identity_every=None))
    assert result.reason is FailureReason.IDENTITY_NOT_CHECKED


def test_long_face_loss_fails() -> None:
    """Covering the camera (no face) for too long fails, and never counts as neutral."""
    result, _ = run(Person(n_faces_at=lambda t: 0 if t >= START + 2.0 else 1))
    assert result.reason is FailureReason.FACE_LOST


def test_not_relaxing_after_action_fails() -> None:
    """Holding the action instead of relaxing fails."""
    result, _ = run(Person(hold_s=10.0))
    assert result.reason is FailureReason.NO_NEUTRAL


def test_stalled_stream_fails() -> None:
    """A one-second hole in the frame stream fails."""
    result, _ = run(Person(), skip=lambda t: START + 2.0 <= t < START + 3.0)
    assert result.reason is FailureReason.FRAME_GAP


def test_expired_challenge_fails() -> None:
    """The overall time limit applies even to an honest user."""
    result, _ = run(Person(), challenge=make_challenge(expiry=2.0))
    assert result.reason is FailureReason.EXPIRED


# =============================================================== thresholds
def test_per_user_threshold_is_used() -> None:
    """A weak smile passes the default threshold but not a higher personal one."""
    weak_smile = pose("SMILE", mouthSmileLeft=0.45, mouthSmileRight=0.45)  # score ≈ 0.69

    def perform(action: str) -> dict:
        """Weak smile, normal other actions."""
        return weak_smile if action == "SMILE" else pose(action)

    passed, _ = run(Person(perform=perform))
    assert passed.passed, passed
    failed, _ = run(Person(perform=perform), thresholds={ActionId.SMILE: 0.9})
    assert failed.reason is FailureReason.TIMEOUT
    assert failed.steps == ()


def test_threshold_must_be_above_neutral_level() -> None:
    """A threshold at or below the neutral level is a configuration error."""
    with pytest.raises(ValueError):
        verifier(thresholds={ActionId.SMILE: SETTINGS.neutral_max_activation})


# =============================================================== API details
def test_finished_verifier_ignores_more_frames() -> None:
    """After the verdict, further frames change nothing."""
    v = verifier()
    result, _ = simulate(v, Person(), start=START)
    later = v.process(FrameFeatures(START + 60.0, 2, pose("SMILE"), OTHER, 2))
    assert later.result is result
    assert later.state is VerifierState.PASSED


def test_timestamps_must_not_go_backwards() -> None:
    """Out-of-order frames are a caller bug."""
    v = verifier(template=None)
    v.process(FrameFeatures(START + 1.0, 1, neutral()))
    with pytest.raises(ValueError):
        v.process(FrameFeatures(START + 0.5, 1, neutral()))


def test_empty_challenge_rejected() -> None:
    """A challenge must have at least one step."""
    with pytest.raises(ValueError):
        ChallengeVerifier(Challenge("n", (), START, START + 30), SETTINGS)


def test_template_is_normalized_copy() -> None:
    """Template length does not matter; similarity uses its direction."""
    result, _ = run(Person(), template=ME * 42.0)
    assert result.passed, result


def test_scores_reported_for_debug_overlay() -> None:
    """Updates carry the frame's action scores while the challenge runs."""
    _, updates = run(Person())
    running = [u for u in updates if u.state is VerifierState.ACTION]
    assert running and all(u.scores is not None for u in running)


# =============================================================== random challenges
@pytest.mark.parametrize("seed", range(40))
def test_honest_users_pass_random_challenges(seed: int) -> None:
    """Real random challenges (any order, any action) pass for varied honest users."""
    rng = np.random.default_rng(seed)
    challenge = generate_challenge(list(ActionId), SETTINGS, now=START)
    person = Person(reaction_s=float(rng.uniform(0.25, 1.0)), hold_s=float(rng.uniform(0.3, 0.8)))
    result, _ = simulate(ChallengeVerifier(challenge, SETTINGS, ME), person, start=START)
    assert result.passed, (challenge.actions, person, result)


@pytest.mark.parametrize("seed", range(20))
def test_attacks_fail_random_challenges(seed: int) -> None:
    """A photo, a fixed replay and 'every face at once' fail every random challenge."""
    challenge = generate_challenge(list(ActionId), SETTINGS, now=START)
    everything = pose("SMILE", "RAISE_EYEBROWS", "FROWN", "OPEN_MOUTH", "CLOSE_EYES")
    attackers = [
        Person(face_at=lambda t: neutral()),
        Person(perform=lambda action: everything),
        Person(face_at=lambda t: pose("SMILE") if int(t * 2) % 3 == 0 else neutral()),
    ]
    for attacker in attackers:
        result, _ = simulate(ChallengeVerifier(challenge, SETTINGS, ME), attacker, start=START)
        assert not result.passed, (challenge.actions, result)


# =============================================================== no per-step window
def test_no_window_allows_slow_reactions() -> None:
    """With the per-step window disabled, a 5-second reaction still passes."""
    result, _ = run(Person(reaction_s=5.0), challenge=make_challenge(window=None))
    assert result.passed, result


def test_no_window_photo_ends_with_expiry() -> None:
    """With no window a photo cannot TIMEOUT; the overall expiry still rejects it."""
    challenge = make_challenge(window=None, expiry=10.0)
    result, _ = run(Person(face_at=lambda t: neutral()), challenge=challenge)
    assert result.reason is FailureReason.EXPIRED


def test_default_settings_have_no_window() -> None:
    """Generated challenges currently carry no per-step window (documented in config)."""
    challenge = generate_challenge(list(ActionId), SETTINGS, now=START)
    assert all(step.window_s is None for step in challenge.steps)


def looping_video(*order: str, period: float = 2.6, action_s: float = 0.6) -> Person:
    """A recording of the enrolled user that repeats ``order`` forever, with pauses."""

    def face(t: float) -> dict:
        """The recording's face at time t."""
        index, offset = divmod(t - START, period)
        performing = period - action_s <= offset
        return pose(order[int(index) % len(order)]) if performing else neutral()

    return Person(face_at=face)


@pytest.mark.parametrize(
    "order",
    [
        ("OPEN_MOUTH", "SMILE", "FROWN"),
        ("SMILE", "OPEN_MOUTH", "FROWN"),
        ("RAISE_EYEBROWS", "SMILE", "FROWN", "OPEN_MOUTH"),
        ("SMILE", "SMILE", "FROWN", "OPEN_MOUTH"),
    ],
)
def test_looping_video_cannot_wait_for_the_right_action(order: tuple[str, ...]) -> None:
    """Without a window a loop still fails: the first wrong action ends the challenge."""
    result, _ = run(looping_video(*order), challenge=make_challenge(window=None))
    assert result.reason is FailureReason.WRONG_ACTION


def test_movement_started_in_time_but_completed_late_fails() -> None:
    """Starting to move is not enough: the threshold must be reached within the window."""

    def slow_smile(t: float) -> dict:
        """A smile that creeps up over several seconds."""
        amount = min(1.0, max(0.0, (t - START - 1.2) / 4))
        smile = pose("SMILE")
        return {n: v + amount * (smile[n] - v) for n, v in neutral().items()}

    result, updates = run(Person(face_at=slow_smile), challenge=make_challenge(window=1.0))
    assert any(u.prompt_started for u in updates)
    assert result.reason is FailureReason.TIMEOUT
