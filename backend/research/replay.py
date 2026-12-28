"""Feeds recorded frames through the product's own analysis, verifier and decision.

A replay is only meaningful while the verifier issues the prompts the person really saw.
If changed settings move a prompt, the result is ``MISALIGNED``; if the recording ends
before there is a verdict it is ``INCONCLUSIVE``. Both are reported and left out of the
error rates instead of being counted as a success or failure of anybody.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from facekey.api.frames import FrameProcessor
from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.challenge import Challenge, ChallengeStep
from facekey.core.enrollment import EnrollmentResult, EnrollmentSession
from facekey.core.frame_features import FrameFeatures
from facekey.core.verifier import ChallengeVerifier, VerifierResult
from research.dataset import Dataset, Kind, Prompt, Session
from research.recorder import EmbeddingSchedule, drop_embedding, settings_snapshot


class Status(StrEnum):
    """Whether a replay can be used."""

    OK = "OK"
    MISALIGNED = "MISALIGNED"
    INCONCLUSIVE = "INCONCLUSIVE"


# ----------------------------------------------------------- frames → features
def extract(
    session: Session, frames: Sequence[bytes], processor: FrameProcessor, settings: Settings
) -> list[FrameFeatures]:
    """Analyze the frames, with face recognition as often as in the product."""
    schedule = EmbeddingSchedule(settings)
    live = set(session.embedded)
    face_found = False
    features = []
    for i, (t, data) in enumerate(zip(session.timestamps, frames, strict=True)):
        embed = session.kind is not Kind.CALIBRATION and schedule.wants(
            t, force=i in live or not face_found
        )
        frame = processor.process(data, t, embed=embed)
        face_found = face_found or frame.embedding is not None
        features.append(frame)
    return features


def _cache_key(settings: Settings) -> str:
    """Identifies everything the analysis depends on."""
    relevant = {
        k: v for k, v in settings_snapshot(settings).items() if k.startswith(("face_", "identity_"))
    }
    relevant["model"] = settings.insightface_model_name
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def _save_cache(path: Path, key: str, features: Sequence[FrameFeatures]) -> None:
    """Store features as plain arrays."""
    names = sorted({name for f in features for name in f.blendshapes})
    embedded = [i for i, f in enumerate(features) if f.embedding is not None]
    np.savez_compressed(
        path,
        key=key,
        names=np.array(names, dtype=str),
        n_faces=[f.n_faces for f in features],
        identity_n_faces=[
            -1 if f.identity_n_faces is None else f.identity_n_faces for f in features
        ],
        blendshapes=np.array([[f.blendshapes.get(n, np.nan) for n in names] for f in features]),
        embedded=np.array(embedded, dtype=int),
        embeddings=np.array([features[i].embedding for i in embedded]),
    )


def _load_cache(path: Path, key: str, timestamps: Sequence[float]) -> list[FrameFeatures] | None:
    """Read features back, or ``None`` if they were made with other settings."""
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["key"]) != key:
            return None
        names = [str(n) for n in data["names"]]
        embeddings = dict(zip(data["embedded"].tolist(), data["embeddings"], strict=True))
        n_faces, id_faces = data["n_faces"].tolist(), data["identity_n_faces"].tolist()
        shapes = data["blendshapes"]
    return [
        FrameFeatures(
            timestamp=t,
            n_faces=n_faces[i],
            blendshapes={
                n: float(v) for n, v in zip(names, shapes[i], strict=True) if not np.isnan(v)
            },
            embedding=embeddings.get(i),
            identity_n_faces=None if id_faces[i] < 0 else id_faces[i],
        )
        for i, t in enumerate(timestamps)
    ]


def save_features(
    dataset: Dataset, session: Session, features: Sequence[FrameFeatures], settings: Settings
) -> None:
    """Keep features that were already extracted, next to the recording."""
    _save_cache(dataset.session_dir(session.id) / "features.npz", _cache_key(settings), features)


def load_features(
    dataset: Dataset,
    session: Session,
    make_processor: Callable[[], FrameProcessor],
    settings: Settings,
) -> list[FrameFeatures]:
    """Features of a session; analyzed once, then cached next to the recording."""
    path = dataset.session_dir(session.id) / "features.npz"
    cached = _load_cache(path, _cache_key(settings), session.timestamps)
    if cached is not None:
        return cached
    processor = make_processor()  # one per video: it tracks the face between frames
    try:
        features = extract(session, list(dataset.frames(session)), processor, settings)
    finally:
        processor.close()
    save_features(dataset, session, features, settings)
    return features


# --------------------------------------------------------------------- prompts
class _PromptCheck:
    """Compares the prompts of a replay with the recorded ones."""

    def __init__(self, recorded: Sequence[Prompt], tolerance_s: float) -> None:
        """Expect ``recorded``, each within ``tolerance_s``."""
        self._recorded = recorded
        self._tolerance_s = tolerance_s
        self._n = 0

    def matches(self, t: float, action: ActionId | None) -> bool:
        """Check the next prompt."""
        if self._n >= len(self._recorded):
            return False
        expected = self._recorded[self._n]
        self._n += 1
        return expected.action == action and abs(expected.t - t) <= self._tolerance_s


class _ScriptedDelays:
    """Hands out the recorded delays again."""

    def __init__(self, delays: Sequence[float]) -> None:
        """Start with the first delay."""
        self._delays = iter(delays)

    def sample(self, population: list, k: int) -> list:
        """Not used by an enrollment."""
        raise NotImplementedError

    def uniform(self, a: float, b: float) -> float:
        """The next recorded delay (the longest one if there are no more)."""
        return next(self._delays, b)


# --------------------------------------------------------------------- replays
@dataclass(frozen=True)
class EnrollmentReplay:
    """Outcome of a replayed enrollment; ``result`` is ``None`` if it failed."""

    status: Status
    result: EnrollmentResult | None = None


def replay_enrollment(
    session: Session, features: Sequence[FrameFeatures], settings: Settings
) -> EnrollmentReplay:
    """Enroll again from the recorded frames."""
    check = _PromptCheck(session.prompts, settings.research_prompt_tolerance_s)
    enrollment = EnrollmentSession(session.actions, settings, _ScriptedDelays(session.delays))
    for frame in features:
        update = enrollment.process(frame)
        if update.prompt_started and not check.matches(frame.timestamp, update.action):
            return EnrollmentReplay(Status.MISALIGNED)
        if update.finished:
            return EnrollmentReplay(Status.OK, update.result)
    return EnrollmentReplay(Status.INCONCLUSIVE)


@dataclass(frozen=True)
class ChallengeReplay:
    """Outcome of a replayed challenge; ``result`` is set if the status is OK."""

    status: Status
    result: VerifierResult | None = None


def replay_challenge(
    session: Session,
    features: Sequence[FrameFeatures],
    settings: Settings,
    template: np.ndarray | None,
    thresholds: Mapping[ActionId, float],
) -> ChallengeReplay:
    """Verify the recorded challenge again; without a template the identity is ignored."""
    steps = tuple(
        ChallengeStep(action, delay, settings.challenge_step_window_s)
        for action, delay in zip(session.actions, session.delays, strict=True)
    )
    challenge = Challenge(session.id, steps, 0.0, settings.challenge_expiry_s)
    verifier = ChallengeVerifier(challenge, settings, template, thresholds)
    check = _PromptCheck(session.prompts, settings.research_prompt_tolerance_s)
    for frame in features:
        update = verifier.process(frame if template is not None else drop_embedding(frame))
        step = verifier.current_step
        if update.prompt_started and not check.matches(frame.timestamp, step and step.action):
            return ChallengeReplay(Status.MISALIGNED)
        if update.result is not None:
            return ChallengeReplay(Status.OK, update.result)
    return ChallengeReplay(Status.INCONCLUSIVE)
