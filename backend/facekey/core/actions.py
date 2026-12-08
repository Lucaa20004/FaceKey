"""The six voluntary facial actions FaceKey can ask for, and how they are scored.

FaceKey checks facial ACTIONS (muscle movements done on request), never emotions:
``SMILE`` means "the mouth corners are pulled up", nothing about how the user feels.

Everything that defines an action lives in this one module so it is easy to tune
(use ``scripts/live_debug.py`` to watch the scores live):

* :data:`SCORE_RANGES` maps raw blendshape values to a 0..1 activation score.
* :data:`ACTIONS` holds each action's instruction, blendshapes, score function and
  conflict list (actions that must stay low while this one is performed).

Decision thresholds (what score counts as "performed" or "neutral") are NOT here:
they are per-user (Phase 4) or in ``config.py``.

Left/right: MediaPipe's left/right names may refer to the image side rather than the
person's side depending on mirroring. No action depends on which side is which:
``HALF_SMILE`` accepts either side, all others use both sides together.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

Blendshapes = Mapping[str, float]


class ActionId(StrEnum):
    """Identifiers of the six facial actions."""

    SMILE = "SMILE"
    RAISE_EYEBROWS = "RAISE_EYEBROWS"
    FROWN = "FROWN"
    OPEN_MOUTH = "OPEN_MOUTH"
    CLOSE_EYES = "CLOSE_EYES"
    HALF_SMILE = "HALF_SMILE"


@dataclass(frozen=True)
class ScoreRange:
    """Linear mapping of a raw value to 0..1: ``floor`` → 0, ``ceiling`` → 1."""

    floor: float
    ceiling: float

    def __post_init__(self) -> None:
        """Reject empty or inverted ranges."""
        if not self.ceiling > self.floor:
            raise ValueError("ceiling must be greater than floor")

    def normalize(self, raw: float) -> float:
        """Map ``raw`` into 0..1, clipping values outside the range."""
        return min(1.0, max(0.0, (raw - self.floor) / (self.ceiling - self.floor)))


# --------------------------------------------------------------------- tuning
#: Raw value at which each action starts to count (floor) and is fully done (ceiling).
#: Initial defaults, to be tuned with scripts/live_debug.py.
SCORE_RANGES: dict[ActionId, ScoreRange] = {
    ActionId.SMILE: ScoreRange(0.10, 0.60),
    ActionId.RAISE_EYEBROWS: ScoreRange(0.15, 0.60),
    ActionId.FROWN: ScoreRange(0.10, 0.50),
    ActionId.OPEN_MOUTH: ScoreRange(0.10, 0.50),
    ActionId.CLOSE_EYES: ScoreRange(0.35, 0.75),
    ActionId.HALF_SMILE: ScoreRange(0.10, 0.45),
}

#: Weight of cheek squint (AU6) in the SMILE raw value; the rest is mouth corners (AU12).
SMILE_CHEEK_WEIGHT = 0.15


# ---------------------------------------------------------- raw value helpers
def bs(blendshapes: Blendshapes, name: str) -> float:
    """Read one blendshape score, clipped to 0..1 (missing names count as 0)."""
    return min(1.0, max(0.0, float(blendshapes.get(name, 0.0))))


def raw_smile(b: Blendshapes) -> float:
    """Both mouth corners up (weaker side counts) plus a little cheek squint."""
    corners = min(bs(b, "mouthSmileLeft"), bs(b, "mouthSmileRight"))
    cheeks = (bs(b, "cheekSquintLeft") + bs(b, "cheekSquintRight")) / 2
    return (1 - SMILE_CHEEK_WEIGHT) * corners + SMILE_CHEEK_WEIGHT * cheeks


def raw_half_smile(b: Blendshapes) -> float:
    """Difference between the two mouth corners (one side up, either side)."""
    return abs(bs(b, "mouthSmileLeft") - bs(b, "mouthSmileRight"))


def raw_raise_eyebrows(b: Blendshapes) -> float:
    """Inner brow raise (AU1) and outer brow raise (AU2), equally weighted."""
    outer = (bs(b, "browOuterUpLeft") + bs(b, "browOuterUpRight")) / 2
    return (bs(b, "browInnerUp") + outer) / 2


def raw_frown(b: Blendshapes) -> float:
    """Both brows lowered (AU4)."""
    return (bs(b, "browDownLeft") + bs(b, "browDownRight")) / 2


def raw_open_mouth(b: Blendshapes) -> float:
    """Jaw dropped (AU25 + AU26)."""
    return bs(b, "jawOpen")


def raw_close_eyes(b: Blendshapes) -> float:
    """Both eyes closed; the more open eye counts, so a wink is not enough."""
    return min(bs(b, "eyeBlinkLeft"), bs(b, "eyeBlinkRight"))


# ----------------------------------------------------------------- definitions
@dataclass(frozen=True)
class ActionDefinition:
    """Everything FaceKey knows about one facial action."""

    id: ActionId
    instruction: str
    """Text shown to the user."""
    approx_au: str
    """Approximate FACS action units, for documentation."""
    blendshapes: tuple[str, ...]
    """MediaPipe blendshapes the score is computed from."""
    raw_fn: Callable[[Blendshapes], float]
    """Blendshapes → raw value (before normalization)."""
    conflicts: frozenset[ActionId]
    """Actions that must stay low while this one is performed (specificity)."""

    def score(self, blendshapes: Blendshapes) -> float:
        """Activation score 0..1 of this action for one frame's blendshapes."""
        return SCORE_RANGES[self.id].normalize(self.raw_fn(blendshapes))


_A = ActionId

#: All actions. Conflict lists are initial defaults: they leave out movements that
#: naturally come together (a strong smile narrows the eyes, frowning squints them,
#: squeezing the eyes shut pulls the brows down), so honest users are not penalized.
ACTIONS: dict[ActionId, ActionDefinition] = {
    _A.SMILE: ActionDefinition(
        id=_A.SMILE,
        instruction="Smile",
        approx_au="AU6 + AU12",
        blendshapes=("mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight"),
        raw_fn=raw_smile,
        conflicts=frozenset({_A.RAISE_EYEBROWS, _A.FROWN, _A.OPEN_MOUTH, _A.HALF_SMILE}),
    ),
    _A.RAISE_EYEBROWS: ActionDefinition(
        id=_A.RAISE_EYEBROWS,
        instruction="Raise your eyebrows",
        approx_au="AU1 + AU2",
        blendshapes=("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
        raw_fn=raw_raise_eyebrows,
        conflicts=frozenset({_A.FROWN, _A.SMILE, _A.HALF_SMILE, _A.OPEN_MOUTH, _A.CLOSE_EYES}),
    ),
    _A.FROWN: ActionDefinition(
        id=_A.FROWN,
        instruction="Frown",
        approx_au="AU4",
        blendshapes=("browDownLeft", "browDownRight"),
        raw_fn=raw_frown,
        conflicts=frozenset({_A.RAISE_EYEBROWS, _A.SMILE, _A.HALF_SMILE, _A.OPEN_MOUTH}),
    ),
    _A.OPEN_MOUTH: ActionDefinition(
        id=_A.OPEN_MOUTH,
        instruction="Open your mouth",
        approx_au="AU25 + AU26",
        blendshapes=("jawOpen",),
        raw_fn=raw_open_mouth,
        conflicts=frozenset({_A.SMILE, _A.HALF_SMILE, _A.FROWN, _A.RAISE_EYEBROWS, _A.CLOSE_EYES}),
    ),
    _A.CLOSE_EYES: ActionDefinition(
        id=_A.CLOSE_EYES,
        instruction="Close your eyes",
        approx_au="AU43",
        blendshapes=("eyeBlinkLeft", "eyeBlinkRight"),
        raw_fn=raw_close_eyes,
        conflicts=frozenset({_A.RAISE_EYEBROWS, _A.OPEN_MOUTH, _A.SMILE, _A.HALF_SMILE}),
    ),
    _A.HALF_SMILE: ActionDefinition(
        id=_A.HALF_SMILE,
        instruction="Smile with one side",
        approx_au="AU12 unilateral",
        blendshapes=("mouthSmileLeft", "mouthSmileRight"),
        raw_fn=raw_half_smile,
        conflicts=frozenset({_A.SMILE, _A.RAISE_EYEBROWS, _A.FROWN, _A.OPEN_MOUTH, _A.CLOSE_EYES}),
    ),
}


# ------------------------------------------------------------------ public API
def score_action(action: ActionId, blendshapes: Blendshapes) -> float:
    """Activation score 0..1 of one action."""
    return ACTIONS[action].score(blendshapes)


def score_all(blendshapes: Blendshapes) -> dict[ActionId, float]:
    """Activation scores 0..1 of all six actions for one frame."""
    return {action_id: d.score(blendshapes) for action_id, d in ACTIONS.items()}


def max_conflict(action: ActionId, scores: Mapping[ActionId, float]) -> float:
    """Highest score among the actions that conflict with ``action`` (0 if none)."""
    return max((scores.get(c, 0.0) for c in ACTIONS[action].conflicts), default=0.0)


def is_specific(action: ActionId, scores: Mapping[ActionId, float], max_allowed: float) -> bool:
    """True if every conflicting action stays below ``max_allowed`` (specificity check).

    ``max_allowed`` comes from ``Settings.specificity_max_conflict``.
    """
    return max_conflict(action, scores) < max_allowed
