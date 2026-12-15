"""Synthetic data for tests: blendshapes, poses and a simulated person (no camera, no model)."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from facekey.core.frame_features import BLENDSHAPE_NAMES, FrameFeatures

#: Typical resting values: everything near zero, eyes slightly lidded.
NEUTRAL_LEVELS = {name: 0.02 for name in BLENDSHAPE_NAMES} | {
    "_neutral": 0.9,
    "eyeBlinkLeft": 0.1,
    "eyeBlinkRight": 0.1,
}

#: Clear, textbook versions of each action (overrides on top of neutral).
ACTION_POSES: dict[str, dict[str, float]] = {
    "SMILE": {
        "mouthSmileLeft": 0.8,
        "mouthSmileRight": 0.75,
        "cheekSquintLeft": 0.4,
        "cheekSquintRight": 0.4,
        "eyeBlinkLeft": 0.3,  # smiling narrows the eyes a bit
        "eyeBlinkRight": 0.3,
    },
    "RAISE_EYEBROWS": {"browInnerUp": 0.8, "browOuterUpLeft": 0.7, "browOuterUpRight": 0.7},
    "FROWN": {"browDownLeft": 0.6, "browDownRight": 0.55},
    "OPEN_MOUTH": {"jawOpen": 0.65},
    "CLOSE_EYES": {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.85, "browDownLeft": 0.15},
    "HALF_SMILE": {"mouthSmileLeft": 0.7, "mouthSmileRight": 0.05},
}


def neutral(**overrides: float) -> dict[str, float]:
    """A neutral face, with optional blendshape overrides."""
    return NEUTRAL_LEVELS | overrides


def pose(*actions: str, **overrides: float) -> dict[str, float]:
    """A face performing the given action(s) at once, with optional overrides."""
    result = dict(NEUTRAL_LEVELS)
    for action in actions:
        result |= ACTION_POSES[action]
    return result | overrides


# --------------------------------------------------------------------------
# Simulated person + frame stream for verifier tests (Phase 3)
# --------------------------------------------------------------------------
#: Identity embeddings for "the enrolled user" and "somebody else" (orthogonal).
ME = np.eye(8, dtype=np.float32)[0]
OTHER = np.eye(8, dtype=np.float32)[1]


@dataclass
class Person:
    """A simulated person in front of the camera, reacting to the verifier's prompts.

    By default an honest user: relaxed face, reacts ``reaction_s`` after each prompt,
    holds the requested action for ``hold_s``, then relaxes. Override any of the
    callables to model attacks (photo, replay, second face, other person, ...).
    """

    reaction_s: float = 0.4
    hold_s: float = 0.5
    identity_every: int | None = 5
    """Attach an embedding every N frames (None = identity never runs)."""
    perform: Callable[[str], dict[str, float]] = field(default=lambda action: pose(action))
    """Blendshapes the person shows when doing an action."""
    face_at: Callable[[float], dict[str, float] | None] = field(default=lambda t: None)
    """Optional override of the whole face at time t (None = react to prompts)."""
    n_faces_at: Callable[[float], int] = field(default=lambda t: 1)
    identity_faces_at: Callable[[float], int | None] = field(default=lambda t: None)
    """InsightFace face count at t (None = same as n_faces_at)."""
    embedding_at: Callable[[float], np.ndarray] = field(default=lambda t: ME)

    def blendshapes(self, t: float, prompt_t: float | None, action: str | None) -> dict:
        """What the face looks like at time t given the last prompt."""
        override = self.face_at(t)
        if override is not None:
            return override
        if action is not None and prompt_t is not None:
            start = prompt_t + self.reaction_s
            if start <= t < start + self.hold_s:
                return self.perform(action)
        return neutral()


class SeededRandom:
    """Repeatable stand-in for ``secrets.SystemRandom`` (tests only, never the product)."""

    def __init__(self, seed: int) -> None:
        """Create the generator."""
        self._rng = np.random.default_rng(seed)

    def sample(self, population: list, k: int) -> list:
        """Pick ``k`` distinct items in random order."""
        return [population[i] for i in self._rng.permutation(len(population))[:k]]

    def uniform(self, a: float, b: float) -> float:
        """Random float in [a, b]."""
        return float(self._rng.uniform(a, b))


@dataclass
class StyledPerson(Person):
    """A person with a personal way of moving: gradual rise and fall, own intensity.

    ``jitter`` varies every repetition a little, as real people do (seeded by ``seed``).
    """

    intensity: float = 1.0
    """Fraction of the textbook pose reached at the apex."""
    rise_s: float = 0.2
    fall_s: float = 0.3
    jitter: float = 0.05
    """Relative standard deviation of intensity and timings between repetitions."""
    seed: int = 0

    def __post_init__(self) -> None:
        """Create the person's own random generator."""
        self._rng = np.random.default_rng(self.seed)
        self._rep: tuple[float, np.ndarray] | None = None

    def blendshapes(self, t: float, prompt_t: float | None, action: str | None) -> dict:
        """Neutral face blended towards the pose along a rise-hold-fall envelope."""
        override = self.face_at(t)
        if override is not None:
            return override
        if action is None or prompt_t is None:
            return neutral()
        if self._rep is None or self._rep[0] != prompt_t:  # new repetition
            self._rep = (prompt_t, np.clip(self._rng.normal(1.0, self.jitter, 4), 0.7, 1.3))
        k_int, k_rise, k_hold, k_fall = self._rep[1]
        rise, hold, fall = self.rise_s * k_rise, self.hold_s * k_hold, self.fall_s * k_fall
        s = t - prompt_t - self.reaction_s
        amount = float(np.interp(s, [0, rise, rise + hold, rise + hold + fall], [0, 1, 1, 0]))
        amount *= self.intensity * k_int
        target = self.perform(action)
        return {n: v + amount * (target[n] - v) for n, v in neutral().items()}


def simulate_enrollment(
    session, person: Person, *, fps: float = 15.0, start: float = 100.0, max_s: float = 400.0
):
    """Feed frames from ``person`` into an enrollment session until it finishes.

    Returns (last update, all updates).
    """
    prompt_t: float | None = None
    action: str | None = None
    updates = []
    for i in range(int(max_s * fps)):
        t = start + i / fps
        n = person.n_faces_at(t)
        bs = person.blendshapes(t, prompt_t, action) if n else {}
        identity_runs = person.identity_every and i % person.identity_every == 0
        emb = person.embedding_at(t) if identity_runs and n else None
        update = session.process(FrameFeatures(t, n, bs, emb, n if identity_runs else None))
        updates.append(update)
        if update.prompt_started:
            prompt_t, action = t, update.action.value
        if update.finished:
            return update, updates
    raise AssertionError("enrollment did not finish")


def simulate(
    verifier,
    person: Person,
    *,
    fps: float = 15.0,
    start: float = 100.0,
    max_s: float = 40.0,
    skip: Callable[[float], bool] = lambda t: False,
):
    """Feed frames from ``person`` into ``verifier`` until it finishes.

    ``skip(t)`` drops frames (to simulate a stalled stream). Returns (result, updates).
    """
    prompt_t: float | None = None
    action: str | None = None
    updates = []
    for i in range(int(max_s * fps)):
        t = start + i / fps
        if skip(t):
            continue
        n = person.n_faces_at(t)
        bs = person.blendshapes(t, prompt_t, action) if n else {}
        emb, id_faces = None, None
        if person.identity_every and i % person.identity_every == 0:
            id_faces = person.identity_faces_at(t)
            id_faces = n if id_faces is None else id_faces
            emb = person.embedding_at(t) if id_faces else None
        update = verifier.process(FrameFeatures(t, n, bs, emb, id_faces))
        updates.append(update)
        if update.prompt_started:
            prompt_t, action = t, verifier.current_step.action.value
        if update.finished:
            return update.result, updates
    raise AssertionError("verifier did not finish")
