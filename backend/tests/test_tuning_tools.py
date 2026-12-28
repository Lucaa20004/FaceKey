"""Tests for the Phase 7b tools: calibration, tuning, study plan, quality, guided session."""

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from facekey.config import Settings
from facekey.core.actions import ACTIONS, SCORE_RANGES, ActionId, ScoreRange
from facekey.core.identity import FaceEmbedding
from research import analysis, plan, quality, report, tuning
from research.dataset import AttackType, Dataset, Kind, Label, Role, Session
from research.recorder import CalibrationDriver, Recorder, settings_snapshot
from research.replay import load_features
from tests.simulated_study import (
    FakeProcessor,
    add_attempt,
    add_enrollment,
    add_participant,
    person,
    photo,
    record,
)
from tests.synthetic import Person, neutral, pose
from tests.test_research import load_script

SETTINGS = Settings(_env_file=None, enrollment_reps_per_action=2, challenge_expiry_s=12)
record_session = load_script("record_session")


def calibrating(
    rest: dict[str, float] | None = None, strength: float = 1.0, side: str | None = None
) -> Person:
    """Somebody with their own resting face, strength and an involuntary side movement."""

    def perform(action: str) -> dict[str, float]:
        """The requested pose, weaker or with something else added."""
        relaxed, target = neutral(**(rest or {})), pose(action, *([side] if side else []))
        return {n: max(v, v + strength * (target[n] - v)) for n, v in relaxed.items()}

    someone = Person(reaction_s=0.5, hold_s=1.6, perform=perform)
    original = someone.blendshapes

    def blendshapes(t: float, prompt_t: float | None, action: str | None) -> dict:
        """Between the prompts, show the person's own resting face."""
        shown = original(t, prompt_t, action)
        return neutral(**(rest or {})) if shown == neutral() else shown

    someone.blendshapes = blendshapes
    return someone


def calibrate(dataset: Dataset, code: str, someone: Person) -> tuning.Sample:
    """Record, save and load one calibration."""
    add_participant(dataset, code, role=Role.TUNING)
    recorder = record(CalibrationDriver(SETTINGS), someone, SETTINGS)
    session = recorder.session(code)
    dataset.save_session(session, recorder.frames)
    return tuning.sample(session, load_features(dataset, session, FakeProcessor, SETTINGS))


# ============================================================== calibration
def test_calibration_follows_the_clock_whatever_the_face_does(tmp_path: Path) -> None:
    """Even a photo gets every instruction, at fixed times and in a fixed order."""
    recorder = record(CalibrationDriver(SETTINGS), photo("P01"), SETTINGS)
    session = recorder.session("P01")
    assert session.kind is Kind.CALIBRATION and session.hold_s == 2.0
    assert [p.action for p in session.prompts] == [a for a in ActionId for _ in range(3)]
    gaps = np.diff([p.t for p in session.prompts])
    assert np.allclose(gaps, 4.5, atol=1 / 15 + 1e-6)
    assert session.embedded == []


def test_suggestion_fixes_faces_that_the_present_ranges_misread(tmp_path: Path) -> None:
    """Naturally low brows look like a frown now, and a weak smile is not seen."""
    dataset = Dataset(tmp_path)
    low_brows = {"browDownLeft": 0.25, "browDownRight": 0.25}
    samples = [
        calibrate(dataset, "T01", calibrating(rest=low_brows)),
        calibrate(dataset, "T02", calibrating()),
        calibrate(dataset, "T03", calibrating(strength=0.8)),
    ]
    now = {
        (f.participant_id, f.action): f
        for s in samples
        for f in tuning.fit(s, SCORE_RANGES, SETTINGS)
    }
    assert now["T01", ActionId.FROWN].neutral == 0  # would never get past "Relax your face"
    ranges = tuning.suggest(samples, SETTINGS)
    assert set(ranges) == set(ActionId)
    results = [f for s in samples for f in tuning.fit(s, ranges, SETTINGS)]
    assert len(results) == 18 and all(f.good and f.saturated == 0 for f in results)


def test_action_without_a_difference_is_not_given_a_range(tmp_path: Path) -> None:
    """If nobody moves, there is nothing to suggest, also for a photo of a smile."""
    smiling = Person(face_at=lambda t: pose("SMILE"))
    frozen = calibrate(Dataset(tmp_path), "T02", smiling)
    assert tuning.suggest([frozen], SETTINGS) == {}
    still = calibrate(Dataset(tmp_path), "T01", photo("P01"))
    assert tuning.suggest([still], SETTINGS) == {}
    text = tuning.tuning_report([still], SETTINGS)
    assert "No usable difference" in text and "Too few people" in text


def test_cross_check_uses_only_the_other_people(tmp_path: Path) -> None:
    """An unusual face looks fine in its own suggestion but not in the fair preview."""
    dataset = Dataset(tmp_path)
    odd = {"browDownLeft": 0.4, "browDownRight": 0.4}
    samples = [calibrate(dataset, f"T0{i}", calibrating()) for i in (1, 2)]
    samples.append(calibrate(dataset, "T03", calibrating(rest=odd)))
    preview = {(f.participant_id, f.action): f for f in tuning.cross_check(samples, SETTINGS)}
    assert not preview["T03", ActionId.FROWN].good and preview["T03", ActionId.SMILE].good
    assert tuning.cross_check(samples[:1], SETTINGS) == []


def test_involuntary_side_movements_are_found(tmp_path: Path) -> None:
    """Somebody whose brows go up with every action would always be NOT_SPECIFIC."""
    one = calibrate(Dataset(tmp_path), "T01", calibrating(side="RAISE_EYEBROWS"))
    found = tuning.conflicts([one], tuning.suggest([one], SETTINGS), SETTINGS)
    smile = next(c for c in found if c.action is ActionId.SMILE)
    assert smile.other is ActionId.RAISE_EYEBROWS and smile.share == 1 and smile.listed
    assert "consider removing" in tuning.tuning_report([one], SETTINGS)


def test_changed_score_ranges_are_mentioned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results from before and after the tuning cannot be mixed up unnoticed."""
    dataset = Dataset(tmp_path)
    add_participant(dataset, "P01")
    thresholds = add_enrollment(dataset, "P01", SETTINGS).thresholds
    args = (dataset, SETTINGS, thresholds, person("P01"), "P01", "P01", Label.GENUINE)
    add_attempt(*args)
    monkeypatch.setitem(SCORE_RANGES, ActionId.CLOSE_EYES, ScoreRange(0.3, 0.8))
    notes = report.warnings(analysis.evaluate(dataset, FakeProcessor, SETTINGS))
    assert any("`range CLOSE_EYES` is now 0.3-0.8" in n and "0.35-0.75" in n for n in notes)
    assert set(ACTIONS) == {ActionId(k[6:]) for k in settings_snapshot(SETTINGS) if "range " in k}


# ===================================================================== plan
def test_plan_uses_allowed_conditions_only() -> None:
    """The plan itself follows the rules, and typos are refused."""
    for block in plan.GENUINE_PLAN:
        plan.check_conditions(block.conditions)
    for wrong in ({"light": "dimm"}, {"Light": "dim"}, {"weather": "rain"}):
        with pytest.raises(ValueError, match="Allowed: light=normal/dim"):
            plan.check_conditions(wrong)


def test_progress_counts_denied_attempts_too(tmp_path: Path) -> None:
    """Otherwise people would repeat until it works, and the FRR would be wrong."""
    dataset = Dataset(tmp_path)
    add_participant(dataset, "P01")
    add_participant(dataset, "T01", role=Role.TUNING)
    assert plan.progress(dataset.participant("P01"), []).missing[0] == "enrollment"
    thresholds = add_enrollment(dataset, "P01", SETTINGS).thresholds
    normal = dict(plan.GENUINE_PLAN[0].conditions)
    common = (dataset, SETTINGS, thresholds)
    add_attempt(*common, person("P01"), "P01", "P01", Label.GENUINE, **normal)
    add_attempt(*common, photo("P01"), "P01", "P01", Label.GENUINE, **normal)  # is denied
    add_attempt(*common, photo("P01"), "T01", "P01", Label.ATTACK, AttackType.SCREEN_PHOTO)
    state = plan.progress(dataset.participant("P01"), dataset.sessions())
    assert state.genuine == (2, 0, 0, 0) and state.next_block == 0
    assert "genuine 2/10 (light=normal distance=normal angle=front)" in state.missing
    assert "screen_photo 1/3" in state.missing and "enrollment" not in state.missing
    text = plan.overview(dataset)
    assert "T01 [tuning]: calibration" in text


def test_tuning_group_never_enters_the_results(tmp_path: Path) -> None:
    """Automatically, without remembering --exclude."""
    dataset = Dataset(tmp_path)
    for code, role in (("P01", Role.TEST), ("P02", Role.TUNING)):
        add_participant(dataset, code, role=role)
        thresholds = add_enrollment(dataset, code, SETTINGS).thresholds
        add_attempt(dataset, SETTINGS, thresholds, person(code), code, code, Label.GENUINE)
    result = analysis.evaluate(dataset, FakeProcessor, SETTINGS)
    assert set(result.participants) == {"P01"} and len(result.attempts) == 1


# ================================================================== quality
def test_timing_problems() -> None:
    """Slow, stalled and good videos."""
    good = list(np.arange(0, 5, 1 / 15))
    assert quality.timing_problems(good, SETTINGS) == []
    assert "5 images per second" in quality.timing_problems(list(np.arange(0, 5, 0.2)), SETTINGS)[0]
    assert "stopped for" in quality.timing_problems([*good, good[-1] + 0.9], SETTINGS)[0]


def test_image_problems_respect_the_condition() -> None:
    """Dim or far is a problem only if it is not being tested."""
    dark = np.full((480, 640, 3), 30, np.uint8)
    small = FaceEmbedding(np.ones(2), (300.0, 200.0, 350.0, 260.0), 0.9)
    problems = quality.image_problems([dark], [[small]], {}, SETTINGS)
    assert len(problems) == 2 and "dark" in problems[0] and "small" in problems[1]
    assert len(quality.image_problems([dark], [[small]], {"light": "dim"}, SETTINGS)) == 1
    assert len(quality.image_problems([dark], [[small]], {"distance": "far"}, SETTINGS)) == 1
    assert "No face" in quality.image_problems([dark + 100], [[]], {}, SETTINGS)[0]


def test_denied_attempt_is_not_a_quality_problem(tmp_path: Path) -> None:
    """The check must not hint at the outcome."""
    dataset = Dataset(tmp_path)
    add_participant(dataset, "P01")
    thresholds = add_enrollment(dataset, "P01", SETTINGS).thresholds
    args = (dataset, SETTINGS, thresholds, photo("P01"), "P01", "P01", Label.GENUINE)
    session = add_attempt(*args)
    features = load_features(dataset, session, FakeProcessor, SETTINGS)
    assert quality.replay_problems(session, features, SETTINGS, thresholds) == []
    cut = quality.replay_problems(session, features[:20], SETTINGS, thresholds)
    assert "INCONCLUSIVE" in cut[0]


# =========================================================== guided session
class FakeEmbedder:
    """Finds one normal-sized face in every sample picture."""

    def __init__(self, _settings: Settings) -> None:
        """Nothing to load."""

    def embed_all(self, _image: np.ndarray) -> list[FaceEmbedding]:
        """The same face every time."""
        return [FaceEmbedding(np.ones(2), (200.0, 100.0, 400.0, 350.0), 0.9)]


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable:
    """A recording station whose camera shows a simulated person."""
    seeds = itertools.count(1)

    def make(someone: Callable[[int], Person], answers: Callable[[str], str]):
        """Build the station; ``someone(seed)`` sits in front of the camera."""

        def film(recorder: Recorder, _camera: int) -> bool:
            """Run the driver with the simulated person."""
            done = record(recorder.driver, someone(next(seeds)), SETTINGS)
            recorder.__dict__.update(done.__dict__)
            return True

        monkeypatch.setattr(record_session, "film", film)
        monkeypatch.setattr(record_session, "SharedEmbedder", FakeEmbedder)
        monkeypatch.setattr(record_session, "CameraFrameProcessor", lambda *_a: FakeProcessor())
        bright = np.full((480, 640, 3), 120, np.uint8)
        monkeypatch.setattr(record_session, "decode_jpeg", lambda *_a: bright)
        return record_session.Station(Dataset(tmp_path), SETTINGS, 0, answers)

    return make


def answer(question: str) -> str:
    """An experimenter who keeps everything and a participant who likes FaceKey a bit."""
    if question.startswith("k = keep"):
        return "k"
    return "4" if question[0].isdigit() else ""


def test_guided_session_can_be_interrupted_and_continued(studio: Callable) -> None:
    """Stop after some attempts, continue, and end up with exactly the planned data."""
    station = studio(lambda seed: person("P01", seed), answer)
    add_participant(station.dataset, "P01")
    starts = itertools.count()

    def stop_early(question: str) -> str:
        """Stop at the fifth start."""
        return "s" if "Enter = start" in question and next(starts) == 4 else answer(question)

    assert record_session.guided_session(station, "P01", stop_early) is False
    state = plan.progress(station.dataset.participant("P01"), station.dataset.sessions())
    assert state.enrolled and state.genuine == (3, 0, 0, 0)

    assert record_session.guided_session(station, "P01", answer) is True
    sessions = station.dataset.sessions()
    assert len(sessions) == 1 + sum(b.count for b in plan.GENUINE_PLAN)
    state = plan.progress(station.dataset.participant("P01"), sessions)
    assert not [m for m in state.missing if not m.endswith("0/3")]  # only the attacks
    # The features were cached while checking the quality.
    n = FakeProcessor.frames_analyzed
    result = analysis.evaluate(station.dataset, FakeProcessor, SETTINGS)
    assert FakeProcessor.frames_analyzed == n
    assert len(result.usable) == 19


def test_guided_enrollment_leaves_out_an_impossible_action(studio: Callable) -> None:
    """The failed enrollment is kept for the statistics; the next one works."""

    def cannot_frown(seed: int) -> Person:
        """Frowning does not work for this person."""
        return person("P01", seed, perform=lambda a: neutral() if a == "FROWN" else pose(a))

    station = studio(cannot_frown, lambda q: "y" if "Leave it out" in q else answer(q))
    add_participant(station.dataset, "P01")
    ask = station._ask
    assert record_session.guided_enrollment(station, "P01", ask)
    failed, good = station.dataset.sessions()
    assert failed.thresholds == {} and ActionId.FROWN in failed.actions
    assert ActionId.FROWN not in good.actions and len(good.thresholds) == 5


def test_discarded_recordings_leave_only_a_number(studio: Callable) -> None:
    """No image is written, but the report will mention it."""
    station = studio(lambda seed: calibrating(), lambda q: "d")
    add_participant(station.dataset, "T01", role=Role.TUNING)
    assert station.record(CalibrationDriver(SETTINGS), "T01") is None
    assert station.dataset.participant("T01").discarded == 1
    assert not (station.dataset.root / "sessions").exists()


def test_tuning_session_and_script(
    studio: Callable, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Consent, calibration and the suggestion, through the real command lines."""
    station = studio(lambda seed: calibrating(), answer)
    settings = SETTINGS.model_copy(update={"research_data_dir": station.dataset.root})
    monkeypatch.setattr(record_session, "get_settings", lambda: settings)
    replies = iter(["I AGREE", "n", "n", "", "k"])
    monkeypatch.setattr("builtins.input", lambda _q="": next(replies))
    # Default arguments were bound to the real input() at import time.
    monkeypatch.setattr(record_session.record_consent, "__defaults__", (input, Role.TEST))
    monkeypatch.setattr(record_session.guided_session, "__defaults__", (input,))
    monkeypatch.setattr(record_session.Station.__init__, "__defaults__", (input,))
    assert record_session.main(["session", "T01", "--tuning"]) == 0
    assert station.dataset.participant("T01").role is Role.TUNING

    tune = load_script("tune")
    monkeypatch.setattr(tune, "get_settings", lambda: settings)
    assert tune.main() == 0
    assert "ActionId.SMILE: ScoreRange(" in capsys.readouterr().out
    assert len(list((station.dataset.root / "reports").glob("tuning-*.md"))) == 1


def test_test_group_cannot_be_used_for_tuning(tmp_path: Path) -> None:
    """The two groups must stay separate."""
    dataset = Dataset(tmp_path)
    add_participant(dataset, "P01")
    parse = record_session.build_parser().parse_args
    with pytest.raises(SystemExit, match="test group"):
        record_session.run(parse(["calibrate", "P01"]), dataset, SETTINGS)
    with pytest.raises(SystemExit, match="test group"):
        record_session.run(parse(["session", "P01", "--tuning"]), dataset, SETTINGS)
    with pytest.raises(ValueError, match="unknown condition"):
        record_session.run(
            parse(["genuine", "P01", "--condition", "light=dimm"]), dataset, SETTINGS
        )


def test_calibration_sessions_are_validated() -> None:
    """A calibration without its clock could not be analyzed."""
    recorder = record(CalibrationDriver(SETTINGS), photo("P01"), SETTINGS)
    values = recorder.session("P01").model_dump()
    with pytest.raises(ValueError, match="hold time"):
        Session.model_validate(values | {"hold_s": None})
