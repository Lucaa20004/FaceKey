"""Tests for the evaluation harness, with simulated people whose results are known."""

import csv
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from facekey.config import BACKEND_DIR, Settings
from facekey.core.actions import ActionId
from facekey.core.signature import activation_thresholds
from research import analysis, metrics, plan, replay, report
from research.analysis import System
from research.dataset import AttackType, Consent, ConsentError, Dataset, Label, Participant
from research.replay import Status
from tests.simulated_study import (
    FakeProcessor,
    add_attempt,
    add_enrollment,
    add_participant,
    add_study,
    face,
    person,
    photo,
)

SETTINGS = Settings(_env_file=None, enrollment_reps_per_action=3, challenge_expiry_s=12)


def load_script(name: str):
    """Import a file of the scripts folder."""
    spec = importlib.util.spec_from_file_location(name, BACKEND_DIR / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


record_session = load_script("record_session")


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """The simulated study (read-only: tests must not change it)."""
    dataset = Dataset(tmp_path_factory.mktemp("study"))
    add_study(dataset, SETTINGS)
    return dataset


@pytest.fixture(scope="module")
def evaluation(study: Dataset) -> analysis.Evaluation:
    """Its evaluation with unchanged settings."""
    return analysis.evaluate(study, FakeProcessor, SETTINGS)


@pytest.fixture
def small(tmp_path: Path) -> Dataset:
    """A new dataset with P01 enrolled and P02 known."""
    dataset = Dataset(tmp_path / "data")
    add_participant(dataset, "P01")
    add_participant(dataset, "P02")
    add_enrollment(dataset, "P01", SETTINGS)
    return dataset


# ================================================================== metrics
def test_wilson_interval() -> None:
    """Known values, and a useful upper limit when nothing was observed."""
    low, high = metrics.Rate(10, 100).interval
    assert (low, high) == (pytest.approx(0.0552, abs=1e-4), pytest.approx(0.1744, abs=1e-4))
    low, high = metrics.Rate(0, 100).interval
    assert low == pytest.approx(0) and high == pytest.approx(0.0370, abs=1e-4)
    assert metrics.Rate(5, 5).interval[1] == 1.0
    assert metrics.Rate(0, 0).value is None and str(metrics.Rate(0, 0)) == "no data"


@pytest.mark.parametrize(
    ("genuine", "impostor", "expected"),
    [
        ([0.8, 0.9], [0.1, 0.2], 0.0),  # separated
        ([0.1, 0.2], [0.8, 0.9], 1.0),  # the wrong way round
        ([0.5, 0.5], [0.5, 0.5], 0.5),  # indistinguishable
        ([0.4, 0.6, 0.7, 0.8], [0.1, 0.2, 0.3, 0.5], 0.25),
        ([], [0.1], None),
    ],
)
def test_equal_error_rate(genuine: list, impostor: list, expected: float | None) -> None:
    """Hand-made cases."""
    assert metrics.equal_error_rate(genuine, impostor) == (
        None if expected is None else pytest.approx(expected)
    )


def test_error_curves_match_the_definition() -> None:
    """Scores equal to the threshold are accepted, as in the product."""
    genuine, impostor = [0.3, 0.6, 0.6, 0.9], [0.1, 0.6]
    for t, far, frr in zip(*metrics.error_curves(genuine, impostor), strict=True):
        assert far == pytest.approx(np.mean([s >= t for s in impostor]))
        assert frr == pytest.approx(np.mean([s < t for s in genuine]))


def test_action_scores() -> None:
    """Precision, recall and F1 from a small confusion table."""
    pairs = [("A", "A"), ("A", "A"), ("A", "B"), ("B", "B"), ("B", None)]
    scores = metrics.action_scores(pairs)
    assert scores["A"].precision == 1.0 and scores["A"].recall == pytest.approx(2 / 3)
    assert scores["A"].f1 == pytest.approx(0.8)
    assert scores["B"].precision == 0.5 and scores["B"].f1 == 0.5


def test_sus_score() -> None:
    """Best, worst and neutral answers; wrong input is refused."""
    assert metrics.sus_score([5, 1] * 5) == 100
    assert metrics.sus_score([1, 5] * 5) == 0
    assert metrics.sus_score([3] * 10) == 50
    with pytest.raises(ValueError):
        metrics.sus_score([6] * 10)


# ====================================================== consent and storage
def test_nothing_is_recorded_without_consent(tmp_path: Path) -> None:
    """Neither the person nor the claimed person may be missing; nothing is written."""
    dataset = Dataset(tmp_path / "data")
    with pytest.raises(SystemExit, match="no consent"), pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            record_session,
            "get_settings",
            lambda: SETTINGS.model_copy(update={"research_data_dir": dataset.root}),
        )
        record_session.main(["enroll", "P01"])
    add_participant(dataset, "P01")
    with pytest.raises(ConsentError):
        dataset.require_consent("P01", "P02")
    assert not (dataset.root / "sessions").exists()


def test_attacks_need_their_own_consent(small: Dataset) -> None:
    """Attacks and deepfakes are agreed to separately, also when saving."""
    plain = Consent(version="1", given_at="now")
    small.save_participant(Participant(id="P01", consent=plain))
    small.require_consent("P02", "P01")
    for attack in AttackType:
        with pytest.raises(ConsentError):
            small.require_consent("P02", "P01", attack)
    before = len(small.sessions())
    with pytest.raises(ConsentError):
        args = (small, SETTINGS, dict.fromkeys(ActionId, 0.4), photo("P01"), "P02", "P01")
        add_attempt(*args, Label.ATTACK, AttackType.MASK)
    assert len(small.sessions()) == before


def test_withdrawing_consent_deletes_every_trace(small: Dataset) -> None:
    """Also recordings where the person was only the one claimed or attacked."""
    thresholds = small.sessions()[0].thresholds
    add_enrollment(small, "P02", SETTINGS)
    add_attempt(
        *(small, SETTINGS, thresholds, photo("P01"), "P02", "P01", Label.ATTACK),
        AttackType.DEEPFAKE,
    )
    assert small.delete_participant("P01") == 2
    assert list(small.participants()) == ["P02"]
    assert [s.participant_id for s in small.sessions()] == ["P02"]
    assert not any("P01" in p.name for p in small.root.rglob("*"))


def test_delete_one_attack_type(small: Dataset) -> None:
    """Deepfakes can be removed after the evaluation without touching the rest."""
    thresholds = small.sessions()[0].thresholds
    args = (small, SETTINGS, thresholds, photo("P01"), "P02", "P01", Label.ATTACK)
    add_attempt(*args, AttackType.DEEPFAKE)
    add_attempt(*args, AttackType.PRINTED_PHOTO)
    assert small.delete_attacks(AttackType.DEEPFAKE) == 1
    assert [s.attack_type for s in small.sessions()] == [None, AttackType.PRINTED_PHOTO]


@pytest.mark.parametrize("code", ["../P01", "a", "Ana Pop", "P01/x", ""])
def test_participant_codes_are_safe_file_names(code: str) -> None:
    """No paths and no full names."""
    with pytest.raises(ValidationError):
        Participant(id=code, consent=Consent(version="1", given_at="now"))


def test_wrong_labels_are_refused(small: Dataset) -> None:
    """Mislabelled sessions would silently distort the statistics."""
    enrollment = small.sessions()[0].model_dump()
    auth = enrollment | {"kind": "auth", "label": "genuine"}
    small.sessions()[0].model_validate(auth)
    for wrong in (
        {"label": None},
        {"label": "impostor"},
        {"label": "attack"},
        {"attack_type": "mask"},
        {"claimed_id": "P02"},
    ):
        with pytest.raises(ValidationError):
            small.sessions()[0].model_validate(auth | wrong)


def test_consent_dialog(tmp_path: Path) -> None:
    """Only the exact words count, and optional questions default to no."""
    dataset = Dataset(tmp_path)
    assert not record_session.record_consent(dataset, "P01", {}, ask=lambda q: "yes")
    assert dataset.participants() == {}
    answers = iter(["I agree", "y", ""])
    assert record_session.record_consent(dataset, "P01", {"age": "18-29"}, lambda q: next(answers))
    saved = dataset.participant("P01")
    assert saved.consent.attacks and not saved.consent.deepfake
    with pytest.raises(SystemExit, match="already exists"):
        record_session.record_consent(dataset, "P01", {}, ask=lambda q: "I AGREE")


def test_questionnaire_asks_again_after_nonsense(small: Dataset) -> None:
    """Only 1 to 5 are accepted; the answers end up with the participant."""
    answers = iter(["", "7", "x", *["3"] * 10])
    record_session.ask_sus(small, "P01", ask=lambda q: next(answers))
    assert small.participant("P01").sus == [3] * 10
    assert "questionnaire" not in plan.overview(small).split("P01")[1].split("P02")[0]


def test_product_never_uses_the_research_code() -> None:
    """The API loads without the only package that can write images."""
    code = (
        "import sys, facekey.api.main; print(any(m.split('.')[0]=='research' for m in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603 - fixed command
        [sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "False"
    for path in (BACKEND_DIR / "facekey").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import research" not in text and "from research" not in text, path


# =================================================================== replay
def test_recordings_come_back_byte_for_byte(small: Dataset) -> None:
    """The evaluation sees exactly the recorded images, and notices missing ones."""
    session = small.sessions()[0]
    frames = list(small.frames(session))
    path = small.session_dir(session.id) / "frames.mjpg"
    assert b"".join(frames) == path.read_bytes() and len(frames) == len(session.timestamps)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        list(small.frames(session))


def test_replay_reproduces_the_live_enrollment(small: Dataset) -> None:
    """Same thresholds as during the recording."""
    session = small.sessions()[0]
    features = replay.load_features(small, session, FakeProcessor, SETTINGS)
    again = replay.replay_enrollment(session, features, SETTINGS)
    assert again.status is Status.OK and again.result is not None
    assert activation_thresholds(again.result.profiles) == session.thresholds


def test_feature_cache(small: Dataset) -> None:
    """The slow analysis runs once, and again only when its own settings change."""
    session = small.sessions()[0]
    first = replay.load_features(small, session, FakeProcessor, SETTINGS)
    n = FakeProcessor.frames_analyzed
    tuned = SETTINGS.model_copy(update={"fusion_threshold": 0.9})
    second = replay.load_features(small, session, FakeProcessor, tuned)
    assert FakeProcessor.frames_analyzed == n
    for a, b in zip(first, second, strict=True):
        assert (a.timestamp, a.n_faces, a.identity_n_faces) == (
            b.timestamp,
            b.n_faces,
            b.identity_n_faces,
        )
        assert dict(a.blendshapes) == dict(b.blendshapes)
        assert (a.embedding is None) == (b.embedding is None)
        assert a.embedding is None or np.array_equal(a.embedding, b.embedding)
    other = SETTINGS.model_copy(update={"face_max_faces": 3})
    replay.load_features(small, session, FakeProcessor, other)
    assert FakeProcessor.frames_analyzed == 2 * n - (n - len(session.timestamps))


def replay_genuine(small: Dataset, **changes: object) -> replay.ChallengeReplay:
    """Record P01 with SETTINGS and replay with changed settings."""
    thresholds = small.sessions()[0].thresholds
    args = (small, SETTINGS, thresholds, person("P01", seed=5), "P01", "P01", Label.GENUINE)
    session = add_attempt(*args)
    settings = SETTINGS.model_copy(update=changes)
    features = replay.load_features(small, session, FakeProcessor, settings)
    return replay.replay_challenge(session, features, settings, face("P01"), thresholds)


def test_stricter_time_limit_can_be_tested_on_old_recordings(small: Dataset) -> None:
    """A step window only ends a challenge earlier, so the recording stays valid."""
    assert replay_genuine(small, challenge_step_window_s=3.0).result.passed
    strict = replay_genuine(small, challenge_step_window_s=0.3)
    assert strict.status is Status.OK and strict.result.reason == "TIMEOUT"


def test_moved_prompts_are_detected(small: Dataset) -> None:
    """If the prompt would now come later, the recorded reaction means nothing."""
    moved = replay_genuine(small, neutral_min_duration_s=0.7)
    assert moved.status is Status.MISALIGNED and moved.result is None


def test_recording_that_ends_too_early(small: Dataset) -> None:
    """A photo recorded until the old expiry says nothing about a longer one."""
    thresholds = small.sessions()[0].thresholds
    args = (small, SETTINGS, thresholds, photo("P01"), "P02", "P01", Label.ATTACK)
    session = add_attempt(*args, AttackType.SCREEN_PHOTO)
    features = replay.load_features(small, session, FakeProcessor, SETTINGS)
    longer = SETTINGS.model_copy(update={"challenge_expiry_s": 60})
    short = replay.replay_challenge(session, features, SETTINGS, face("P01"), thresholds)
    assert short.result.reason == "EXPIRED"
    assert (
        replay.replay_challenge(session, features, longer, face("P01"), thresholds).status
        is Status.INCONCLUSIVE
    )


# =============================================================== evaluation
def test_known_study_gives_known_results(evaluation: analysis.Evaluation) -> None:
    """9 genuine + 3 attacks + 1 impostor, and 9 x 2 cross comparisons."""
    attempts = evaluation.usable
    assert len(attempts) == len(evaluation.attempts) == 9 + 3 + 1 + 18
    # Photos carry the right face: face recognition accepts all of them, the challenge none.
    assert report.attack_rate(attempts, System.FACE) == metrics.Rate(3, 3)
    assert report.attack_rate(attempts, System.CHALLENGE) == metrics.Rate(0, 3)
    assert report.attack_rate(attempts, System.FULL) == metrics.Rate(0, 3)
    for system in System:
        assert report.far(attempts, system) == metrics.Rate(0, 19)
        assert report.frr(attempts, system) == metrics.Rate(0, 9)
    assert evaluation.enrollments == {code: ["OK"] for code in ("P01", "P02", "P03")}
    assert evaluation.changed_settings == {} and evaluation.skipped == []


def test_impostors_still_reveal_whether_the_challenge_works(
    evaluation: analysis.Evaluation,
) -> None:
    """They fail on identity, but were recorded to the end and judged for liveness."""
    impostor = next(a for a in evaluation.attempts if a.label is Label.IMPOSTOR and not a.cross)
    assert impostor.failure == "IDENTITY_MISMATCH" and impostor.challenge_passed
    assert impostor.similarity == pytest.approx(0.0)


def test_signature_layer_is_measured_separately(evaluation: analysis.Evaluation) -> None:
    """The movement styles differ, so the signature alone separates most people."""
    genuine, impostor, _ = report.score_sets(evaluation)["Expression signature"]
    assert len(genuine) == 9 and len(impostor) == 19
    assert np.mean(genuine) > np.mean(impostor) + 0.2


def test_detected_actions(evaluation: analysis.Evaluation) -> None:
    """Honest simulated users always do what is asked."""
    assert len(evaluation.detections) == 27
    assert all(requested == found for requested, found in evaluation.detections)


def test_excluding_people_removes_them_everywhere(study: Dataset) -> None:
    """The tuning group must not influence the result in any role."""
    result = analysis.evaluate(study, FakeProcessor, SETTINGS, exclude=["P02"])
    assert set(result.participants) == {"P01", "P03"}
    people = {i for a in result.attempts for i in (a.participant_id, a.claimed_id)}
    assert people == {"P01", "P03"}


def test_sessions_without_enrollment_are_skipped(small: Dataset) -> None:
    """They are reported, not counted."""
    thresholds = dict.fromkeys(list(ActionId)[:3], 0.4)
    args = (small, SETTINGS, thresholds, person("P02"), "P02", "P02", Label.GENUINE)
    session = add_attempt(*args)
    assert analysis.evaluate(small, FakeProcessor, SETTINGS).skipped == [session.id]


# =================================================================== report
def test_report_contents(study: Dataset, tmp_path: Path) -> None:
    """Tables, charts, data and warnings are all there."""
    tuned = SETTINGS.model_copy(update={"fusion_threshold": 0.72})
    result = analysis.evaluate(study, FakeProcessor, tuned)
    path = report.write_report(result, tmp_path / "out")
    text = path.read_text(encoding="utf-8")
    for expected in (
        "| Face only | 0.0%",
        "100.0% [43.9%, 100.0%] (3/3)",
        "printed_photo",
        "light = dim",
        "group: age = 18-29",
        "SMILE",
        "mean 80.0 (n = 3)",
        "time limit is **disabled**",
        "`fusion_threshold` is now 0.72, but some recordings used 0.7.",
    ):
        assert expected in text, expected
    assert not any(bad in text for bad in ("nan", "inf]", "None"))
    names = {p.name for p in path.parent.iterdir()}
    charts = {f"{n}.{e}" for n in ("systems", "thresholds", "groups") for e in ("png", "pdf")}
    assert names == charts | {"report.md", "attempts.csv", "settings.json"}
    with (path.parent / "attempts.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == len(result.attempts)
    assert "encryption" not in (path.parent / "settings.json").read_text()


def test_report_with_very_little_data(small: Dataset, tmp_path: Path) -> None:
    """One genuine attempt and nothing else still gives a readable report."""
    thresholds = small.sessions()[0].thresholds
    args = (small, SETTINGS, thresholds, person("P01", seed=3), "P01", "P01", Label.GENUINE)
    add_attempt(*args)
    result = analysis.evaluate(small, FakeProcessor, SETTINGS)
    text = report.write_report(result, tmp_path / "out").read_text(encoding="utf-8")
    assert "No attack recordings yet." in text and "no answers yet" in text
    assert not math.isnan(result.attempts[0].duration_s)


def test_evaluate_explains_skipped_recordings(
    small: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recordings without a usable enrollment are not reported as 'no recordings'."""
    script = load_script("evaluate")
    settings = SETTINGS.model_copy(update={"research_data_dir": small.root})
    monkeypatch.setattr(script, "get_settings", lambda: settings)
    monkeypatch.setattr(script, "CameraFrameProcessor", lambda *_args: FakeProcessor())
    with pytest.raises(SystemExit, match="no authentication recordings"):
        script.main([])
    thresholds = dict.fromkeys(list(ActionId)[:3], 0.4)
    add_attempt(small, SETTINGS, thresholds, person("P02"), "P02", "P02", Label.GENUINE)
    with pytest.raises(SystemExit, match="1 recordings found"):
        script.main([])
    with pytest.raises(SystemExit, match="Unknown participants"):
        script.main(["--exclude", "P99"])
