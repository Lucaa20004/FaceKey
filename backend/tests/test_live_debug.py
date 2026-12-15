"""Tests for the drawing helpers of scripts/live_debug.py (no camera, no window)."""

import importlib.util
from pathlib import Path

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId, score_all
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import FaceEmbedding, l2_normalize
from tests.synthetic import ME, Person, StyledPerson, neutral, pose, simulate, simulate_enrollment

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "live_debug.py"
_spec = importlib.util.spec_from_file_location("live_debug", _SCRIPT)
assert _spec and _spec.loader
live_debug = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(live_debug)

SETTINGS = Settings()


def test_bar_color_reflects_threshold_and_specificity() -> None:
    """Grey below threshold, green when specific, orange when conflicts are high."""
    assert live_debug.bar_color(ActionId.SMILE, score_all(neutral()), SETTINGS) == live_debug.GREY
    assert live_debug.bar_color(ActionId.SMILE, score_all(pose("SMILE")), SETTINGS) == (
        live_debug.GREEN
    )
    both = score_all(pose("SMILE", "FROWN"))
    assert live_debug.bar_color(ActionId.SMILE, both, SETTINGS) == live_debug.ORANGE


def test_draw_panel_and_compose_shapes() -> None:
    """Panel and composed canvas have the expected sizes, with and without a face."""
    face = FrameFeatures(timestamp=0.0, n_faces=1, blendshapes=pose("SMILE"))
    no_face = FrameFeatures(timestamp=0.0, n_faces=0)
    for features in (face, no_face):
        panel = live_debug.draw_panel(480, features, 15.0, SETTINGS, show_raw=True)
        assert panel.shape == (480, live_debug.PANEL_WIDTH, 3)
        frame = np.zeros((480, 640, 3), np.uint8)
        canvas = live_debug.compose(frame, panel, mirror=True)
        assert canvas.shape == (480, 640 + live_debug.PANEL_WIDTH, 3)


class FakeEmbedder:
    """Returns a scripted list of faces for each call (no model)."""

    def __init__(self, faces: list) -> None:
        """Faces to return from every embed_all() call."""
        self.faces = faces
        self.calls = 0

    def embed_all(self, image_bgr: np.ndarray) -> list:
        """Count the call and return the scripted faces."""
        self.calls += 1
        return self.faces


def face_with(embedding: np.ndarray) -> FaceEmbedding:
    """A FaceEmbedding with the given (normalized) embedding."""
    return FaceEmbedding(l2_normalize(embedding), (0.0, 0.0, 10.0, 10.0), 0.9)


FRAME = np.zeros((480, 640, 3), np.uint8)


def test_identity_capture_then_match_and_mismatch() -> None:
    """Capture builds a template; later frames match (same face) or not (other face)."""
    me, other = np.eye(8)[0], np.eye(8)[1]
    fake = FakeEmbedder([face_with(me)])
    monitor = live_debug.IdentityMonitor(fake, SETTINGS)
    monitor.start_capture()
    for _ in range(SETTINGS.enrollment_identity_frames):
        monitor.update(FRAME)
    assert monitor.template is not None and not monitor.capturing
    for _ in range(SETTINGS.identity_check_every_n_frames):
        monitor.update(FRAME)
    assert monitor.is_match()
    fake.faces = [face_with(other)]
    for _ in range(SETTINGS.identity_check_every_n_frames):
        monitor.update(FRAME)
    assert monitor.similarity is not None and not monitor.is_match()


def test_identity_capture_skips_frames_without_exactly_one_face() -> None:
    """Frames with zero or two faces are not used for the template."""
    fake = FakeEmbedder([])
    monitor = live_debug.IdentityMonitor(fake, SETTINGS)
    monitor.start_capture()
    monitor.update(FRAME)
    fake.faces = [face_with(np.ones(8)), face_with(np.ones(8))]
    monitor.update(FRAME)
    assert monitor.builder is not None and monitor.builder.count == 0


def test_identity_checks_only_every_n_frames() -> None:
    """After capture, the model runs once per identity_check_every_n_frames frames."""
    fake = FakeEmbedder([face_with(np.ones(8))])
    monitor = live_debug.IdentityMonitor(fake, SETTINGS)
    monitor.template = l2_normalize(np.ones(8))
    n = SETTINGS.identity_check_every_n_frames
    for _ in range(n * 3):
        monitor.update(FRAME)
    assert fake.calls == 3


def test_identity_clear_forgets_template() -> None:
    """'x' clears the template and similarity."""
    monitor = live_debug.IdentityMonitor(FakeEmbedder([]), SETTINGS)
    monitor.template, monitor.similarity = l2_normalize(np.ones(8)), 0.9
    monitor.clear()
    assert monitor.template is None and monitor.similarity is None


def test_draw_panel_with_identity_states() -> None:
    """The panel renders in every identity state without errors."""
    features = FrameFeatures(timestamp=0.0, n_faces=1, blendshapes=pose("SMILE"))
    monitor = live_debug.IdentityMonitor(FakeEmbedder([]), SETTINGS)
    states = [None, monitor]
    for state in states:
        live_debug.draw_panel(480, features, 15.0, SETTINGS, False, state)
    monitor.start_capture()
    live_debug.draw_panel(480, features, 15.0, SETTINGS, False, monitor)
    monitor.clear()
    monitor.template, monitor.similarity = l2_normalize(np.ones(8)), 0.7
    panel = live_debug.draw_panel(480, features, 15.0, SETTINGS, False, monitor)
    assert panel.shape[1] == live_debug.PANEL_WIDTH


# ------------------------------------------------------------------ challenge mode
def test_with_identity_attaches_embedding_and_count() -> None:
    """When identity ran, its embedding and face count are added to the frame."""
    features = FrameFeatures(timestamp=1.0, n_faces=1, blendshapes=neutral())
    assert live_debug.with_identity(features, None) is features
    faces = [face_with(np.ones(8)), face_with(np.ones(8))]
    enriched = live_debug.with_identity(features, faces)
    assert enriched.identity_n_faces == 2 and enriched.embedding is not None
    assert not enriched.has_single_face
    none_found = live_debug.with_identity(features, [])
    assert none_found.identity_n_faces == 0 and none_found.embedding is None


def test_challenge_session_runs_real_verifier() -> None:
    """A live session passes for an honest simulated user and stays on screen a while."""
    session = live_debug.ChallengeSession(SETTINGS, template=ME)

    class Adapter:
        """Lets simulate() drive the session like a verifier."""

        process = staticmethod(session.feed)

        @property
        def current_step(self):
            """The session verifier's current step."""
            return session.verifier.current_step

    result, _ = simulate(Adapter(), Person(), start=session.challenge.created_at)
    assert result.passed, result
    assert session.finished_at is not None
    assert not session.done_showing(session.finished_at + 1.0)
    assert session.done_showing(session.finished_at + live_debug.ChallengeSession.SHOW_RESULT_S + 1)
    summary = live_debug.describe_result(result)
    assert summary.startswith("Challenge PASSED")
    assert summary.count("reaction") == 3


def test_challenge_overlay_draws_every_state() -> None:
    """The overlay renders before the first frame, while running, and after the verdict."""
    canvas = np.zeros((480, 640 + live_debug.PANEL_WIDTH, 3), np.uint8)
    session = live_debug.ChallengeSession(SETTINGS, template=None)
    live_debug.draw_challenge_overlay(canvas, 640, session)
    t = session.challenge.created_at
    session.feed(FrameFeatures(timestamp=t, n_faces=1, blendshapes=neutral()))
    live_debug.draw_challenge_overlay(canvas, 640, session)
    session.feed(FrameFeatures(timestamp=t + 0.1, n_faces=2, blendshapes=neutral()))
    assert session.update is not None and session.update.finished
    live_debug.draw_challenge_overlay(canvas, 640, session)
    assert canvas[:70, :640].any()


# ----------------------------------------------------------------- enrollment mode
def test_enrollment_then_challenge_with_decision() -> None:
    """Profiles from a live enrollment make the challenge session decide and report."""
    session = live_debug.EnrollmentSession(list(ActionId), SETTINGS)
    last, updates = simulate_enrollment(session, StyledPerson(seed=1))
    assert last.result is not None
    assert live_debug.describe_enrollment(last.result).count("signature threshold") == 6
    canvas = np.zeros((480, 640 + live_debug.PANEL_WIDTH, 3), np.uint8)
    for update in (updates[0], next(u for u in updates if u.prompt_started)):
        live_debug.draw_enrollment_overlay(canvas, 640, update)
    assert canvas[:70, :640].any()

    challenge = live_debug.ChallengeSession(
        SETTINGS, last.result.identity_template, profiles=last.result.profiles
    )

    class Adapter:
        """Lets simulate() drive the session like a verifier."""

        process = staticmethod(challenge.feed)

        @property
        def current_step(self):
            """The session verifier's current step."""
            return challenge.verifier.current_step

    simulate(Adapter(), StyledPerson(seed=2), start=challenge.challenge.created_at)
    assert challenge.decision is not None and challenge.decision.accepted
    assert "ACCEPTED" in live_debug.describe_decision(challenge.decision)
    live_debug.draw_challenge_overlay(canvas, 640, challenge)
