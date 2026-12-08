"""Synthetic blendshape dictionaries for tests (no camera, no model)."""

from facekey.core.frame_features import BLENDSHAPE_NAMES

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
