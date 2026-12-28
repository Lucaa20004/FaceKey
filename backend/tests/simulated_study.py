"""A small simulated study: known people recorded with the real recorder (no camera).

A "JPEG" is the JSON form of what the face analysis would find, as in ``test_api.py``.
"""

import json
from collections.abc import Mapping

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.frame_features import FrameFeatures
from research.dataset import AttackType, Consent, Dataset, Label, Participant, Session
from research.recorder import ChallengeDriver, EnrollmentDriver, Recorder
from tests.synthetic import Person, SeededRandom, StyledPerson, neutral

FPS = 15.0
ACTIONS = [ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH, ActionId.RAISE_EYEBROWS]
#: Different faces, and clearly different ways of moving.
STYLES = {
    "P01": {"intensity": 1.0, "rise_s": 0.2, "hold_s": 0.5},
    "P02": {"intensity": 0.6, "rise_s": 0.6, "hold_s": 1.0},
    "P03": {"intensity": 0.75, "rise_s": 0.3, "hold_s": 0.2},
}


def face(code: str) -> np.ndarray:
    """The person's (orthogonal) face embedding."""
    return np.eye(8, dtype=np.float32)[int(code[1:])]


def person(code: str, seed: int = 0, **overrides: object) -> StyledPerson:
    """A simulated participant; ``overrides`` turn them into an attacker."""
    values = {"embedding_at": lambda t: face(code), "seed": seed} | STYLES[code] | overrides
    return StyledPerson(**values)


def photo(code: str) -> Person:
    """A photo of a participant: right face, no movement."""
    return Person(embedding_at=lambda t: face(code), face_at=lambda t: neutral())


class FakeProcessor:
    """Reads the features directly from the 'frame' and counts its work."""

    frames_analyzed = 0

    def process(self, data: bytes, timestamp: float, *, embed: bool) -> FrameFeatures:
        """Decode one simulated frame."""
        type(self).frames_analyzed += 1
        frame = json.loads(data)
        embedding = np.array(frame["embedding"]) if embed else None
        return FrameFeatures(timestamp, 1, frame["blendshapes"], embedding, 1 if embed else None)

    def close(self) -> None:
        """Nothing to release."""


def record(
    driver: EnrollmentDriver | ChallengeDriver, someone: Person, settings: Settings
) -> Recorder:
    """Let a simulated person follow the driver's prompts until it ends."""
    recorder = Recorder(driver, FakeProcessor(), settings)
    prompt_t: float | None = None
    action: str | None = None
    for i in range(int(400 * FPS)):
        t = i / FPS
        shapes = someone.blendshapes(t, prompt_t, action)
        embedding = [float(v) for v in someone.embedding_at(t)]
        frame = json.dumps({"blendshapes": shapes, "embedding": embedding}).encode()
        n = len(recorder._prompts)
        recorder.add(frame, now=500.0 + t)
        if len(recorder._prompts) > n:
            prompt_t, action = t, recorder._prompts[-1].action.value
        if recorder.finished:
            return recorder
    raise AssertionError("recording did not finish")


def add_participant(dataset: Dataset, code: str, **values: object) -> None:
    """A participant who agreed to everything."""
    consent = Consent(version="test", given_at="2026-01-01", attacks=True, deepfake=True)
    dataset.save_participant(Participant(id=code, consent=consent, **values))


def add_enrollment(dataset: Dataset, code: str, settings: Settings) -> Session:
    """Record and save an enrollment."""
    driver = EnrollmentDriver(ACTIONS, settings, SeededRandom(int(code[1:])))
    recorder = record(driver, person(code, seed=1), settings)
    session = recorder.session(code)
    dataset.save_session(session, recorder.frames)
    return session


def add_attempt(
    dataset: Dataset,
    settings: Settings,
    thresholds: Mapping[ActionId, float],
    someone: Person,
    who: str,
    claims: str,
    label: Label,
    attack_type: AttackType | None = None,
    seed: int = 0,
    **conditions: str,
) -> Session:
    """Record and save an authentication."""
    driver = ChallengeDriver(thresholds, settings, SeededRandom(seed))
    recorder = record(driver, someone, settings)
    session = recorder.session(who, claims, label, attack_type, conditions)
    dataset.save_session(session, recorder.frames)
    return session


def add_study(dataset: Dataset, settings: Settings, genuine: int = 3) -> None:
    """Three enrolled people, genuine attempts, photo attacks and a recorded impostor."""
    groups = {"P01": {"age": "18-29"}, "P02": {"age": "30-49"}, "P03": {"age": "18-29"}}
    thresholds = {}
    for code in STYLES:
        add_participant(dataset, code, groups=groups[code], sus=[4, 2, 4, 1, 4, 2, 5, 2, 4, 2])
        thresholds[code] = add_enrollment(dataset, code, settings).thresholds
    for i, code in enumerate(STYLES):
        for n in range(genuine):
            seed = 10 * i + n
            light = "dim" if n % 3 == 2 else "normal"
            someone = person(code, seed=100 + seed)
            args = (dataset, settings, thresholds[code])
            add_attempt(*args, someone, code, code, Label.GENUINE, seed=seed, light=light)
        attack = AttackType.PRINTED_PHOTO if i else AttackType.SCREEN_PHOTO
        operator = "P02" if code != "P02" else "P01"
        args = (dataset, settings, thresholds[code], photo(code), operator, code)
        add_attempt(*args, Label.ATTACK, attack, seed=50 + i)
    impostor = (dataset, settings, thresholds["P01"], person("P02", seed=7), "P02", "P01")
    add_attempt(*impostor, Label.IMPOSTOR, seed=70)
