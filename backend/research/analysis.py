"""Turns a dataset into attempts and statistics.

Three systems are compared on exactly the same attempts:

* ``FACE``: face recognition only (mean similarity over the attempt),
* ``CHALLENGE``: plus the random challenge,
* ``FULL``: plus the expression signature, i.e. the product's decision.

Impostor attempts are the recorded ones plus *cross comparisons*: every genuine session is
also evaluated as if that person had claimed to be each other enrolled participant.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from facekey.api.frames import FrameProcessor
from facekey.config import Settings
from facekey.core.actions import ActionId, score_all
from facekey.core.frame_features import FrameFeatures
from facekey.core.fusion import decide
from facekey.core.identity import cosine_similarity
from facekey.core.signature import ActionProfile, activation_thresholds, score_steps
from research.dataset import Dataset, Kind, Label, Participant, Role, Session
from research.metrics import sus_score
from research.recorder import settings_snapshot
from research.replay import (
    Status,
    load_features,
    replay_challenge,
    replay_enrollment,
)


class System(StrEnum):
    """What is compared in experiments E1 to E3."""

    FACE = "Face only"
    CHALLENGE = "Face + challenge"
    FULL = "Full system"


@dataclass(frozen=True)
class Enrolled:
    """A participant's templates from their latest usable enrollment."""

    template: np.ndarray
    profiles: Mapping[ActionId, ActionProfile]


@dataclass(frozen=True)
class Attempt:
    """One session evaluated against one claimed identity."""

    session_id: str
    participant_id: str
    claimed_id: str
    label: Label
    attack_type: str | None
    cross: bool
    """True for a cross comparison instead of a recorded impostor."""
    conditions: Mapping[str, str]
    status: Status
    """Of the replay with identity check; only OK attempts enter the error rates."""
    accepted: Mapping[System, bool]
    """Decision of each system (empty unless the status is OK)."""
    failure: str | None
    """Why the full system denied it."""
    similarity: float | None
    """Mean face similarity to the claimed person; ``None`` if no face was found."""
    fused_score: float | None
    """Only if the challenge was passed."""
    signature_score: float | None
    """Of the challenge performance alone, whoever the face belongs to."""
    challenge_status: Status
    challenge_passed: bool
    """Liveness decision alone, ignoring the identity (for APCER and BPCER)."""
    duration_s: float | None


@dataclass
class Evaluation:
    """Everything the report needs."""

    settings: Settings
    participants: Mapping[str, Participant]
    attempts: list[Attempt] = field(default_factory=list)
    detections: list[tuple[str, str | None]] = field(default_factory=list)
    """(requested, detected) action for every prompt of the genuine sessions."""
    enrollments: dict[str, list[str]] = field(default_factory=dict)
    """Outcome (``OK``, ``FAILED`` or a replay status) of each person's enrollments."""
    skipped: list[str] = field(default_factory=list)
    """Sessions whose claimed person has no usable enrollment."""
    changed_settings: dict[str, set[str]] = field(default_factory=dict)
    """Setting → values during recording that differ from the current one."""

    @property
    def usable(self) -> list[Attempt]:
        """Attempts with a verdict."""
        return [a for a in self.attempts if a.status is Status.OK]

    @property
    def sus_scores(self) -> list[float]:
        """Usability scores of all participants who answered."""
        return [sus_score(p.sus) for p in self.participants.values() if p.sus]


def mean_similarity(features: Sequence[FrameFeatures], template: np.ndarray) -> float | None:
    """Mean face similarity over all identity checks of a recording."""
    values = [cosine_similarity(f.embedding, template) for f in features if f.embedding is not None]
    return float(np.mean(values)) if values else None


def detected_actions(
    session: Session, features: Sequence[FrameFeatures], thresholds: Mapping[ActionId, float]
) -> list[tuple[str, str | None]]:
    """What was detected after each prompt, without looking at the requested action.

    The strongest action that reached the person's threshold before the next prompt counts;
    if two are equally strong, the one that was strong for longer.
    """
    pairs: list[tuple[str, str | None]] = []
    ends = [p.t for p in session.prompts[1:]] + [float("inf")]
    for prompt, end in zip(session.prompts, ends, strict=True):
        frames = [
            score_all(f.blendshapes)
            for f in features
            if prompt.t <= f.timestamp < end and f.blendshapes
        ]
        strength = {
            action: (max(s[action] for s in frames), sum(s[action] for s in frames))
            for action in thresholds
            if frames and max(s[action] for s in frames) >= thresholds[action]
        }
        best = max(strength, key=strength.__getitem__) if strength else None
        pairs.append((prompt.action.value, best.value if best else None))
    return pairs


def judge(
    session: Session,
    features: Sequence[FrameFeatures],
    claimed_id: str,
    enrolled: Enrolled,
    settings: Settings,
) -> Attempt:
    """Evaluate one session against one claimed identity."""
    thresholds = activation_thresholds(enrolled.profiles)
    full = replay_challenge(session, features, settings, enrolled.template, thresholds)
    alone = replay_challenge(session, features, settings, None, thresholds)
    similarity = mean_similarity(features, enrolled.template)

    accepted: dict[System, bool] = {}
    decision = None
    if full.result is not None:
        decision = decide(full.result, enrolled.profiles, settings)
        accepted = {
            System.FACE: similarity is not None and similarity >= settings.identity_threshold,
            System.CHALLENGE: full.result.passed,
            System.FULL: decision.accepted,
        }
    passed = alone.result is not None and alone.result.passed
    signature = None
    if alone.result is not None and passed:
        signature = float(np.mean(score_steps(alone.result.steps, enrolled.profiles, settings)))
    cross = claimed_id != session.claimed_id
    return Attempt(
        session_id=session.id,
        participant_id=session.participant_id,
        claimed_id=claimed_id,
        label=Label.IMPOSTOR if cross else Label(session.label or Label.GENUINE),
        attack_type=session.attack_type,
        cross=cross,
        conditions=session.conditions,
        status=full.status,
        accepted=accepted,
        failure=(decision.challenge_failure or decision.reason) if decision else None,
        similarity=similarity,
        fused_score=decision.fused_score if decision else None,
        signature_score=signature,
        challenge_status=alone.status,
        challenge_passed=passed,
        duration_s=full.result.duration_s if full.result else None,
    )


def _changed_settings(sessions: Sequence[Session], settings: Settings) -> dict[str, set[str]]:
    """Settings that had other values while recording."""
    changed: dict[str, set[str]] = {}
    for name, now in settings_snapshot(settings).items():
        then = {str(s.settings[name]) for s in sessions if name in s.settings}
        if then - {str(now)}:
            changed[name] = then - {str(now)}
    return changed


def evaluate(
    dataset: Dataset,
    make_processor: Callable[[], FrameProcessor],
    settings: Settings,
    *,
    exclude: Collection[str] = (),
    progress: Callable[[str], None] = lambda text: None,
) -> Evaluation:
    """Evaluate all recordings, except those involving the participants in ``exclude``.

    The tuning group is always left out: results on the people used to choose the
    settings look better than the system really is.
    """
    known = dataset.participants()
    participants = {
        k: p for k, p in known.items() if k not in exclude and p.role is not Role.TUNING
    }
    sessions = [
        s
        for s in dataset.sessions()
        if s.participant_id in participants
        and s.claimed_id in participants
        and s.kind is not Kind.CALIBRATION
    ]
    result = Evaluation(settings, participants)
    result.changed_settings = _changed_settings(sessions, settings)

    enrolled: dict[str, Enrolled] = {}
    for session in (s for s in sessions if s.kind is Kind.ENROLL):
        progress(f"enrollment {session.id} ({session.participant_id})")
        features = load_features(dataset, session, make_processor, settings)
        replay = replay_enrollment(session, features, settings)
        outcome = replay.status.value
        if replay.result is not None:
            enrolled[session.participant_id] = Enrolled(
                replay.result.identity_template, replay.result.profiles
            )
        elif replay.status is Status.OK:
            outcome = "FAILED"
        result.enrollments.setdefault(session.participant_id, []).append(outcome)

    for session in (s for s in sessions if s.kind is Kind.AUTH):
        progress(f"{session.label} {session.id} ({session.participant_id})")
        own = enrolled.get(session.claimed_id)
        if own is None or not set(session.actions) <= set(own.profiles):
            result.skipped.append(session.id)
            continue
        features = load_features(dataset, session, make_processor, settings)
        result.attempts.append(judge(session, features, session.claimed_id, own, settings))
        if session.label is not Label.GENUINE:
            continue
        result.detections += detected_actions(
            session, features, activation_thresholds(own.profiles)
        )
        for other_id, other in enrolled.items():
            if other_id != session.claimed_id and set(session.actions) <= set(other.profiles):
                result.attempts.append(judge(session, features, other_id, other, settings))
    return result
