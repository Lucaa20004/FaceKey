"""Suggests ``SCORE_RANGES`` and conflict lists from calibration recordings.

In a calibration the instructions follow a fixed clock, so it also works for people whose
face the current settings do not understand yet. For every action the raw values while
relaxed are compared with the raw values while performing it.

The neutral level and the minimum threshold stay as configured; the ranges are fitted to
them. Otherwise two settings would do the same job and fight each other.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ACTIONS, SCORE_RANGES, ActionId, ScoreRange
from facekey.core.frame_features import FrameFeatures
from research.dataset import Session
from research.report import table

#: Time after an instruction in which people are still reading and moving.
_SETTLE_S = 0.7
#: The upper part of a performance counts: people rise and fall inside the time window.
_PEAK_QUANTILE = 75
#: Nearly all relaxed frames must be neutral, but single blinks may stick out.
_RELAXED_QUANTILE = 95
#: Safety margins, so that people who were not recorded also fit.
_RELAXED_TARGET = 0.7
"""Highest relaxed score, as a fraction of the neutral level."""
_HEADROOM = 1.1
"""Ceiling above the strongest person, so that scores do not saturate at 1."""
#: Smallest raw difference between relaxed and active that counts as a movement.
_MIN_MOVEMENT = 0.1
#: A conflict seen in more than this share of honest performances would deny people.
_CONFLICT_SHARE = 0.1

Ranges = Mapping[ActionId, ScoreRange]


@dataclass(frozen=True)
class Performance:
    """One repetition: typical raw value of every action while ``action`` was asked for."""

    action: ActionId
    raw: Mapping[ActionId, float]


@dataclass(frozen=True)
class Sample:
    """What one calibration shows about one person."""

    participant_id: str
    relaxed: Mapping[ActionId, np.ndarray]
    """Raw values of every relaxed frame."""
    performances: tuple[Performance, ...]


def raw_values(frames: Sequence[FrameFeatures]) -> dict[ActionId, np.ndarray]:
    """Raw value of every action in every frame with a face."""
    shapes = [f.blendshapes for f in frames if f.blendshapes]
    return {a: np.array([d.raw_fn(b) for b in shapes], dtype=float) for a, d in ACTIONS.items()}


def sample(session: Session, features: Sequence[FrameFeatures]) -> Sample:
    """Split a calibration into relaxed and active frames by its clock.

    Raises:
        ValueError: if no face was visible while the person should be relaxed.
    """
    if session.hold_s is None:
        raise ValueError(f"{session.id} is not a calibration")
    relaxed: list[FrameFeatures] = []
    performances = []
    relaxed_from = 0.0
    for prompt in session.prompts:
        end = prompt.t + session.hold_s
        relaxed += [f for f in features if relaxed_from + _SETTLE_S <= f.timestamp < prompt.t]
        active = raw_values([f for f in features if prompt.t <= f.timestamp < end])
        if len(active[prompt.action]):
            typical = {a: float(np.percentile(v, _PEAK_QUANTILE)) for a, v in active.items()}
            performances.append(Performance(prompt.action, typical))
        relaxed_from = end
    values = raw_values(relaxed)
    if not len(values[ActionId.SMILE]):
        raise ValueError(f"no face visible while relaxed in {session.id}")
    return Sample(session.participant_id, values, tuple(performances))


def _peaks(one: Sample, action: ActionId) -> list[float]:
    """Raw value of ``action`` in every repetition of it."""
    return [p.raw[action] for p in one.performances if p.action is action]


def suggest(samples: Sequence[Sample], settings: Settings) -> dict[ActionId, ScoreRange]:
    """Ranges with which everybody counts as relaxed and nobody reaches the ceiling.

    Every person has the same weight, and the least relaxed and the strongest one decide.
    An action without data or without a usable difference is left out.
    """
    ranges = {}
    target = _RELAXED_TARGET * settings.neutral_max_activation
    for action in ActionId:
        performed = [s for s in samples if _peaks(s, action)]
        if not performed:
            continue
        relaxed = max(float(np.percentile(s.relaxed[action], _RELAXED_QUANTILE)) for s in samples)
        strongest = max(float(np.median(_peaks(s, action))) for s in performed)
        if strongest - relaxed < _MIN_MOVEMENT:
            continue
        ceiling = min(1.0, _HEADROOM * strongest)
        # Solve (relaxed - floor) / (ceiling - floor) = target for the floor.
        floor = max(0.0, (relaxed - target * ceiling) / (1 - target))
        ranges[action] = ScoreRange(round(floor, 2), round(ceiling, 2))
    return ranges


@dataclass(frozen=True)
class Fit:
    """How well ranges work for one person and action (shares 0..1)."""

    participant_id: str
    action: ActionId
    neutral: float
    """Relaxed frames in which this action is below the neutral level."""
    detected: float
    """Repetitions that reach the minimum threshold."""
    saturated: float
    """Repetitions at the ceiling, where differences between people are lost."""

    @property
    def good(self) -> bool:
        """True if this person could use the action without trouble."""
        return self.neutral >= 0.9 and self.detected >= 0.8


def fit(one: Sample, ranges: Ranges, settings: Settings) -> list[Fit]:
    """Judge ``ranges`` for one person."""
    results = []
    for action, limits in ranges.items():
        scores = [limits.normalize(v) for v in _peaks(one, action)]
        if not scores:
            continue
        relaxed = [limits.normalize(v) for v in one.relaxed[action]]
        results.append(
            Fit(
                participant_id=one.participant_id,
                action=action,
                neutral=float(np.mean([s < settings.neutral_max_activation for s in relaxed])),
                detected=float(np.mean([s >= settings.activation_threshold_min for s in scores])),
                saturated=float(np.mean([s >= 1.0 for s in scores])),
            )
        )
    return results


def cross_check(samples: Sequence[Sample], settings: Settings) -> list[Fit]:
    """Judge each person with ranges suggested from everybody else: a fair preview."""
    people = sorted({s.participant_id for s in samples})
    if len(people) < 2:
        return []
    return [
        result
        for person in people
        for one in samples
        if one.participant_id == person
        for result in fit(
            one, suggest([s for s in samples if s.participant_id != person], settings), settings
        )
    ]


@dataclass(frozen=True)
class Conflict:
    """How often performing ``action`` also triggers ``other``."""

    action: ActionId
    other: ActionId
    share: float
    listed: bool
    """Whether ``other`` is on the conflict list, so that this denies the person."""


def conflicts(samples: Sequence[Sample], ranges: Ranges, settings: Settings) -> list[Conflict]:
    """Involuntary side movements in more than a few honest performances."""
    found = []
    for action in ActionId:
        done = [p for s in samples for p in s.performances if p.action is action]
        for other in ActionId:
            if other is action or other not in ranges or not done:
                continue
            limit = settings.specificity_max_conflict
            share = float(np.mean([ranges[other].normalize(p.raw[other]) >= limit for p in done]))
            if share > _CONFLICT_SHARE:
                found.append(Conflict(action, other, share, other in ACTIONS[action].conflicts))
    return found


# --------------------------------------------------------------------- report
def _fit_rows(results: Sequence[Fit]) -> list[tuple]:
    """One line per action: the average, and who has trouble."""
    rows = []
    for action in ActionId:
        some = [f for f in results if f.action is action]
        if some:
            trouble = sorted({f.participant_id for f in some if not f.good})
            means = (
                np.mean([getattr(f, k) for f in some]) for k in ("neutral", "detected", "saturated")
            )
            rows.append((action, *(f"{m:.0%}" for m in means), ", ".join(trouble) or "nobody"))
    return rows


def tuning_report(samples: Sequence[Sample], settings: Settings) -> str:
    """Markdown with the suggestion, its preview and the present state."""
    ranges = suggest(samples, settings)
    people = sorted({s.participant_id for s in samples})
    header = ["Action", "Relaxed is neutral", "Detected", "At the ceiling", "Trouble for"]
    checked = cross_check(samples, settings)
    current = [f for s in samples for f in fit(s, SCORE_RANGES, settings)]
    missing = [a for a in ActionId if a not in ranges]
    side = [
        (
            c.action,
            c.other,
            f"{c.share:.0%}",
            "**denies honest users: consider removing it from the conflict list**"
            if c.listed
            else "not on the conflict list, no problem",
        )
        for c in conflicts(samples, ranges, settings)
    ]
    snippet = [
        f"    ActionId.{a}: ScoreRange({r.floor:.2f}, {r.ceiling:.2f})," for a, r in ranges.items()
    ]
    parts = [
        "# Tuning suggestion",
        f"From {len(samples)} calibrations of {len(people)} people ({', '.join(people)}). "
        "Keep these people out of the final results.",
        *(
            ["**Too few people:** with fewer than 5 the suggestion may not fit anybody else."]
            if len(people) < 5
            else []
        ),
        "## Suggested ranges",
        "Replace the values of `SCORE_RANGES` in `facekey/core/actions.py`, then run the tests:",
        "```python\n" + "\n".join(snippet) + "\n```",
        *(
            [
                "**No usable difference between relaxed and active:** "
                + ", ".join(missing)
                + ". Look at the recordings, or leave these actions out."
            ]
            if missing
            else []
        ),
        "## Expected for new people",
        "Each person judged with ranges made from the others."
        if checked
        else "Needs calibrations of at least two people.",
        *([table(header, _fit_rows(checked))] if checked else []),
        "## Present ranges, for comparison",
        table(header, _fit_rows(current)),
        "## Side movements",
        "Other actions that were clearly visible while one was performed (suggested ranges).",
        table(["Performed", "Also visible", "Repetitions", "Meaning"], side) if side else "None.",
    ]
    return "\n\n".join(parts) + "\n"
