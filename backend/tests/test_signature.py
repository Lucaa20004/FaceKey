"""Tests for curve extraction, DTW and per-user calibration (synthetic curves only)."""

import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.signature import (
    ActionCurve,
    activation_threshold,
    activation_thresholds,
    build_profile,
    curve_distance,
    distance_to_curves,
    distance_to_score,
    dtw_distance,
    extract_curve,
    leave_one_out_distances,
    score_step,
    score_steps,
    signature_threshold,
)
from facekey.core.verifier import StepResult

SETTINGS = Settings()
LEVEL = SETTINGS.neutral_max_activation
POINTS = SETTINGS.signature_curve_points


def samples(
    peak: float = 0.9,
    onset: float = 0.4,
    rise: float = 0.2,
    hold: float = 0.4,
    fall: float = 0.3,
    fps: float = 15.0,
) -> list[tuple[float, float]]:
    """Verifier-style samples of a rise-hold-fall movement, from prompt to neutral."""
    knots = np.cumsum([onset, rise, hold, fall])
    times = np.arange(0.0, knots[-1] + 0.3, 1 / fps)
    return [(float(t), float(np.interp(t, knots, [0, peak, peak, 0]))) for t in times]


def curve(**kwargs: float) -> ActionCurve:
    """The extracted curve of :func:`samples`."""
    return extract_curve(samples(**kwargs), LEVEL, POINTS)


def step(action: ActionId = ActionId.SMILE, **kwargs: float) -> StepResult:
    """A completed verifier step with the curve of :func:`samples`."""
    points = samples(**kwargs)
    return StepResult(action, 0.0, 0.4, 0.5, points[-1][0], 0.9, 0.0, tuple(points))


# =============================================================== extraction
def test_extract_finds_onset_apex_offset() -> None:
    """Onset and offset are where the line crosses the neutral level."""
    c = extract_curve([(0, 0), (1, 0.4), (2, 0.8), (3, 0.4), (4, 0)], 0.2, 9)
    assert (c.onset_s, c.apex_s, c.offset_s) == pytest.approx((0.5, 2.0, 3.5))
    assert c.duration_s == pytest.approx(3.0)
    assert c.peak == pytest.approx(0.8)
    assert len(c.values) == 9
    assert c.values[0] == pytest.approx(0.2) and c.values[-1] == pytest.approx(0.2)
    assert max(c.values) == pytest.approx(0.8)


def test_extract_keeps_intensity() -> None:
    """Curves are not rescaled: a weak movement stays weak."""
    assert max(curve(peak=0.5).values) == pytest.approx(0.5, abs=0.02)


def test_extract_ignores_earlier_blip() -> None:
    """A short separate movement before the real one (a blink) is not part of it."""
    clean = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.9), (1.5, 0.9), (2.0, 0.0)]
    blip = [(0.0, 0.0), (0.1, 0.5), (0.2, 0.0), *clean[1:]]
    assert extract_curve(blip, LEVEL, POINTS) == extract_curve(clean, LEVEL, POINTS)


def test_extract_movement_touching_the_edges() -> None:
    """Samples that start or end above neutral are used up to the edge."""
    c = extract_curve([(0.0, 0.5), (1.0, 0.8), (2.0, 0.6)], 0.2, 8)
    assert (c.onset_s, c.offset_s) == (0.0, 2.0)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [(0.0, 0.9)],
        [(0.0, 0.0), (1.0, 0.1), (2.0, 0.0)],  # never leaves neutral
        [(0.0, 0.0), (1.0, float("nan")), (2.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.9), (1.0, 0.0)],  # not in time order
        [(1.0, 0.9), (1.0, 0.9)],  # no duration
    ],
)
def test_extract_rejects_unusable_samples(bad: list) -> None:
    """Curves without a measurable movement are errors, not empty signatures."""
    with pytest.raises(ValueError):
        extract_curve(bad, LEVEL, POINTS)


# ====================================================================== DTW
def test_dtw_basics() -> None:
    """Identical → 0; constant offset → that offset; symmetric."""
    a, b = [0.0, 0.5, 1.0, 0.5], [0.0, 1.0, 0.2, 0.1]
    assert dtw_distance(a, a) == 0.0
    assert dtw_distance([0.0] * 5, [0.3] * 5) == pytest.approx(0.3)
    assert dtw_distance([0.0] * 3, [0.3] * 7) == pytest.approx(0.3)
    assert dtw_distance(a, b) == pytest.approx(dtw_distance(b, a))


def test_dtw_hand_computed() -> None:
    """Small example: the repeated 1 is absorbed, the extra 2 costs one unit."""
    assert dtw_distance([0, 1], [0, 1, 1]) == 0.0
    assert dtw_distance([0, 1], [0, 1, 2]) == pytest.approx(1 / 5)


def test_dtw_tolerates_shift_within_band() -> None:
    """A shifted peak is free with a wide band and costs more with a narrow one."""
    a = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    b = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert dtw_distance(a, b, 1.0) == 0.0
    assert dtw_distance(a, b, 0.1) > 0.0


def test_dtw_rejects_empty() -> None:
    """Empty sequences have no distance."""
    with pytest.raises(ValueError):
        dtw_distance([], [1.0])


# ================================================================ distances
def test_frame_rate_hardly_matters() -> None:
    """The same movement at 15 and 30 fps is much closer than the tightest threshold."""
    d = curve_distance(curve(fps=15.0), curve(fps=30.0), SETTINGS)
    assert d < SETTINGS.signature_threshold_min / 2


def test_distance_sees_intensity_and_duration() -> None:
    """Weaker or much longer movements are farther away than natural variation."""
    me = curve()
    similar = curve_distance(me, curve(peak=0.87, hold=0.45), SETTINGS)
    weaker = curve_distance(me, curve(peak=0.5), SETTINGS)
    longer = curve_distance(me, curve(hold=1.5), SETTINGS)
    assert similar < weaker and similar < longer


def test_duration_weight_zero_disables_duration() -> None:
    """Without the duration term only the DTW distance is left."""
    s = Settings(signature_duration_weight=0.0)
    a, b = curve(), curve(hold=1.5)
    assert curve_distance(a, b, s) == dtw_distance(a.values, b.values, s.signature_dtw_band)


def test_median_resists_one_odd_reference() -> None:
    """One bad repetition does not change the distance to the rest."""
    good = [curve()] * 4
    assert distance_to_curves(curve(), [*good, curve(peak=0.35)], SETTINGS) == 0.0
    with pytest.raises(ValueError):
        distance_to_curves(curve(), [], SETTINGS)


# ============================================================== calibration
def test_leave_one_out_excludes_itself() -> None:
    """Each curve is compared with the others only, so an outlier stands out."""
    distances = leave_one_out_distances([curve(), curve(), curve(peak=0.5)], SETTINGS)
    assert distances[2] > distances[0] > 0.0
    with pytest.raises(ValueError):
        leave_one_out_distances([curve()], SETTINGS)


def test_signature_threshold_formula_and_limits() -> None:
    """mean + k·std of the leave-one-out distances, clamped to the configured limits."""
    varied = [curve(peak=p) for p in (0.9, 0.8, 0.7, 0.85, 0.75)]
    d = leave_one_out_distances(varied, SETTINGS)
    wide = Settings(signature_threshold_min=0.0001, signature_threshold_max=10.0)
    expected = np.mean(d) + wide.signature_threshold_std * np.std(d)
    assert signature_threshold(varied, wide) == pytest.approx(expected)
    assert signature_threshold([curve()] * 5, SETTINGS) == SETTINGS.signature_threshold_min
    erratic = [curve(peak=p, hold=h) for p, h in ((1.0, 0.1), (0.35, 3.0), (1.0, 3.0))]
    assert signature_threshold(erratic, SETTINGS) == SETTINGS.signature_threshold_max


def test_activation_threshold_fraction_and_minimum() -> None:
    """Half the mean peak, but never below the absolute minimum."""
    strong = [curve(peak=1.0), curve(peak=0.8)]
    mean_peak = np.mean([c.peak for c in strong])
    assert activation_threshold(strong, SETTINGS) == pytest.approx(0.5 * mean_peak)
    weak = [curve(peak=0.4)] * 2
    assert activation_threshold(weak, SETTINGS) == SETTINGS.activation_threshold_min


def test_profile_contents() -> None:
    """The profile holds the curves, the thresholds and the median reaction time."""
    curves = [curve(onset=o) for o in (0.3, 0.4, 1.5)]
    profile = build_profile(ActionId.SMILE, curves, SETTINGS)
    assert profile.curves == tuple(curves)
    assert profile.reaction_time_s == pytest.approx(curves[1].onset_s)
    assert activation_thresholds({ActionId.SMILE: profile}) == {
        ActionId.SMILE: profile.activation_threshold
    }


# ================================================================== scoring
def test_distance_to_score_scale() -> None:
    """0 → 1, threshold → 0.5, twice the threshold or more → 0."""
    assert [distance_to_score(d, 0.1) for d in (0.0, 0.1, 0.2, 5.0)] == [1.0, 0.5, 0.0, 0.0]


def test_score_step_separates_styles() -> None:
    """The user's own style scores high, a clearly different one low."""
    profile = build_profile(
        ActionId.SMILE, [curve(peak=p) for p in (0.9, 0.88, 0.92, 0.86, 0.9)], SETTINGS
    )
    assert score_step(step(peak=0.89), profile, SETTINGS) > 0.7
    assert score_step(step(peak=0.45, hold=1.2), profile, SETTINGS) < 0.2


def test_scoring_requires_the_right_profile() -> None:
    """Missing or mismatched profiles are caller bugs, never a silent score."""
    profile = build_profile(ActionId.SMILE, [curve()] * 2, SETTINGS)
    with pytest.raises(ValueError):
        score_step(step(ActionId.FROWN), profile, SETTINGS)
    with pytest.raises(ValueError):
        score_steps([step(ActionId.FROWN)], {ActionId.SMILE: profile}, SETTINGS)
