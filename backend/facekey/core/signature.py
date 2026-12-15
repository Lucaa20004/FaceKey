"""Behavior layer: the user's "expression signature" and how new curves compare to it.

While an action is performed, its activation score draws a *curve* over time: it
leaves neutral (onset), reaches its highest point (apex) and relaxes (offset). People
differ in how strongly and how quickly they do this. Enrollment stores several curves
per action; authentication measures how far a new curve is from them.

* :func:`extract_curve` cuts the movement out of the recorded samples and resamples it
  to a fixed number of points, so the camera's frame rate does not matter. Intensity is
  NOT rescaled: how strong the movement is, is part of the signature.
* :func:`curve_distance` is the Dynamic Time Warping (DTW) distance of two curves plus
  a small penalty for different durations (resampling hides the duration from DTW).
* :func:`build_profile` calibrates one action for one user: activation threshold,
  typical reaction time and signature threshold (from leave-one-out distances).

Pure numpy; describes voluntary movements only, never emotions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.verifier import StepResult


@dataclass(frozen=True)
class ActionCurve:
    """One performed action: resampled intensity curve and its timing."""

    values: tuple[float, ...]
    """Activation scores (0..1) at evenly spaced times from onset to offset."""
    onset_s: float
    """Seconds from the prompt until the score left neutral."""
    apex_s: float
    """Seconds from the prompt until the highest score."""
    offset_s: float
    """Seconds from the prompt until the score was neutral again."""
    peak: float
    """Highest recorded score."""

    @property
    def duration_s(self) -> float:
        """Seconds from onset to offset."""
        return self.offset_s - self.onset_s


@dataclass(frozen=True)
class ActionProfile:
    """One user's calibration and signature for one action (numbers only)."""

    action: ActionId
    curves: tuple[ActionCurve, ...]
    """The enrolled repetitions."""
    activation_threshold: float
    """Score this user must reach for the action to count as performed."""
    signature_threshold: float
    """Curve distance up to which a performance is considered typical of this user."""
    reaction_time_s: float
    """Median time from prompt to movement during enrollment."""


# -------------------------------------------------------------------- curves
def _crossing(t0: float, s0: float, t1: float, s1: float, level: float) -> float:
    """Time at which the line between two samples crosses ``level``."""
    return t0 + (level - s0) / (s1 - s0) * (t1 - t0)


def extract_curve(
    samples: Sequence[tuple[float, float]], neutral_level: float, n_points: int
) -> ActionCurve:
    """Cut the movement out of ``(seconds since prompt, score)`` samples and resample it.

    The movement is the uninterrupted stretch at or above ``neutral_level`` around the
    highest score, so an unrelated short movement before it (e.g. a blink) is left out.

    Raises:
        ValueError: if the samples contain no measurable movement.
    """
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    if len(samples) < 2:
        raise ValueError("need at least two samples")
    times, scores = np.asarray(samples, dtype=float).T
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(scores))):
        raise ValueError("samples contain NaN or infinite values")
    if np.any(np.diff(times) < 0):
        raise ValueError("samples must be in time order")
    apex = int(np.argmax(scores))
    if scores[apex] < neutral_level:
        raise ValueError("no movement above the neutral level")

    first = last = apex
    while first > 0 and scores[first - 1] >= neutral_level:
        first -= 1
    while last < len(scores) - 1 and scores[last + 1] >= neutral_level:
        last += 1
    onset, offset = times[first], times[last]
    if first > 0:
        onset = _crossing(
            times[first - 1], scores[first - 1], times[first], scores[first], neutral_level
        )
    if last < len(scores) - 1:
        offset = _crossing(
            times[last], scores[last], times[last + 1], scores[last + 1], neutral_level
        )
    if not offset > onset:
        raise ValueError("movement has no duration")
    values = np.interp(np.linspace(onset, offset, n_points), times, scores)
    return ActionCurve(
        values=tuple(float(v) for v in values),
        onset_s=float(onset),
        apex_s=float(times[apex]),
        offset_s=float(offset),
        peak=float(scores[apex]),
    )


def curve_from_step(step: StepResult, settings: Settings) -> ActionCurve:
    """The normalized curve of a step recorded by the verifier."""
    return extract_curve(
        step.curve, settings.neutral_max_activation, settings.signature_curve_points
    )


# ----------------------------------------------------------------- distances
def dtw_distance(a: Sequence[float], b: Sequence[float], band_fraction: float = 1.0) -> float:
    """Normalized DTW distance of two sequences (0 = same shape).

    DTW matches points of ``a`` and ``b`` in order but may stretch either one locally,
    so a slightly earlier apex costs little. Diagonal moves weigh 2 and the total is
    divided by ``len(a) + len(b)``: the result is an average difference per point,
    within 0..1 for scores within 0..1.

    ``band_fraction`` limits the stretching (Sakoe-Chiba band) to that fraction of the
    sequence length; 1 = unlimited.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("sequences must not be empty")
    band = max(math.ceil(band_fraction * max(n, m)), abs(n - m))
    previous = [0.0] + [math.inf] * m
    for i in range(1, n + 1):
        current = [math.inf] * (m + 1)
        for j in range(max(1, i - band), min(m, i + band) + 1):
            cost = abs(a[i - 1] - b[j - 1])
            current[j] = min(
                previous[j - 1] + 2 * cost,
                previous[j] + cost,
                current[j - 1] + cost,
            )
        previous = current
    return float(previous[m] / (n + m))


def curve_distance(a: ActionCurve, b: ActionCurve, settings: Settings) -> float:
    """DTW distance of the intensities plus the weighted difference in duration.

    The duration term is ``|ln(duration_a / duration_b)|``, so twice as long and half
    as long count the same.
    """
    shape = dtw_distance(a.values, b.values, settings.signature_dtw_band)
    duration = abs(math.log(a.duration_s / b.duration_s))
    return shape + settings.signature_duration_weight * duration


def distance_to_curves(
    curve: ActionCurve, references: Sequence[ActionCurve], settings: Settings
) -> float:
    """Median distance to the reference curves (one odd repetition has little effect)."""
    if not references:
        raise ValueError("need at least one reference curve")
    return float(np.median([curve_distance(curve, r, settings) for r in references]))


# --------------------------------------------------------------- calibration
def leave_one_out_distances(curves: Sequence[ActionCurve], settings: Settings) -> list[float]:
    """Distance of each repetition to the user's other ones: their natural variation."""
    if len(curves) < 2:
        raise ValueError("need at least two curves")
    return [
        distance_to_curves(curve, [*curves[:i], *curves[i + 1 :]], settings)
        for i, curve in enumerate(curves)
    ]


def signature_threshold(curves: Sequence[ActionCurve], settings: Settings) -> float:
    """Acceptance distance: mean + k·std of the leave-one-out distances, within limits.

    The lower limit keeps very consistent users from being rejected for tiny changes;
    the upper limit keeps very inconsistent ones from accepting anybody's curve.
    """
    distances = leave_one_out_distances(curves, settings)
    threshold = float(np.mean(distances) + settings.signature_threshold_std * np.std(distances))
    return min(settings.signature_threshold_max, max(settings.signature_threshold_min, threshold))


def activation_threshold(curves: Sequence[ActionCurve], settings: Settings) -> float:
    """Fraction of the user's mean peak, but never below the absolute minimum."""
    mean_peak = float(np.mean([c.peak for c in curves]))
    return max(
        settings.activation_threshold_min, settings.activation_threshold_fraction * mean_peak
    )


def build_profile(
    action: ActionId, curves: Sequence[ActionCurve], settings: Settings
) -> ActionProfile:
    """Calibrate one action from the user's enrolled repetitions."""
    return ActionProfile(
        action=action,
        curves=tuple(curves),
        activation_threshold=activation_threshold(curves, settings),
        signature_threshold=signature_threshold(curves, settings),
        reaction_time_s=float(np.median([c.onset_s for c in curves])),
    )


def activation_thresholds(profiles: Mapping[ActionId, ActionProfile]) -> dict[ActionId, float]:
    """Per-user thresholds in the form ``ChallengeVerifier`` expects."""
    return {action: profile.activation_threshold for action, profile in profiles.items()}


# ------------------------------------------------------------------- scoring
def distance_to_score(distance: float, threshold: float) -> float:
    """Map a distance to 0..1: 0 → 1, the user's threshold → 0.5, twice that → 0."""
    return min(1.0, max(0.0, 1.0 - distance / (2 * threshold)))


def score_step(step: StepResult, profile: ActionProfile, settings: Settings) -> float:
    """How typical of the enrolled user one performed action is (0..1)."""
    if step.action != profile.action:
        raise ValueError(f"profile is for {profile.action}, step is {step.action}")
    distance = distance_to_curves(curve_from_step(step, settings), profile.curves, settings)
    return distance_to_score(distance, profile.signature_threshold)


def score_steps(
    steps: Sequence[StepResult],
    profiles: Mapping[ActionId, ActionProfile],
    settings: Settings,
) -> tuple[float, ...]:
    """Signature score of every challenge step.

    Raises:
        ValueError: if a step's action was never enrolled (a caller bug: challenges
            must be generated from the enrolled actions).
    """
    missing = [step.action for step in steps if step.action not in profiles]
    if missing:
        raise ValueError(f"no enrolled profile for {', '.join(missing)}")
    return tuple(score_step(step, profiles[step.action], settings) for step in steps)
