"""Live webcam window showing facial-action scores and identity similarity, for tuning.

Dev tool only. Frames are analyzed in memory and shown on screen; nothing is saved.
Templates and signatures captured with ``e``/``s`` live in memory only and are lost on exit.

Usage (from ``backend/``)::

    uv run python scripts/live_debug.py [--camera 0] [--width 640] [--height 480]
                                        [--no-identity]

Keys: ``q``/``Esc`` quit · ``e`` capture an identity template · ``x`` clear it ·
``s`` enroll your signature · ``c`` start a random challenge · ``b`` show raw blendshape
values · ``m`` toggle mirroring.

Action bars: grey = below the minimum activation threshold, green = above it with
conflicting actions low, orange = above it but a conflicting action is also high
(would fail the specificity check). The white tick marks the neutral level.

Identity bar: cosine similarity between the current face and the captured template,
green when it reaches ``identity_threshold`` (red tick), red below it. It is updated
every ``identity_check_every_n_frames`` frames, like the real verifier does.

Challenge (``c``): runs the real :class:`ChallengeVerifier` on the live stream with a
random 3-action challenge, showing each prompt on top of the video and the verdict
(with the failure reason) at the end. Per-step reaction times are printed to the
console. Uses the captured template when identity is enabled (capture it first).

Enrollment (``s``): runs the real :class:`EnrollmentSession` for all six actions (identity
capture, then 5 repetitions each). Afterwards ``c`` uses your personal thresholds and also
shows the final decision (challenge gate + identity and signature scores).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.config import Settings, get_settings  # noqa: E402
from facekey.core.actions import ACTIONS, ActionId, is_specific, score_all  # noqa: E402
from facekey.core.challenge import Challenge, generate_challenge  # noqa: E402
from facekey.core.enrollment import (  # noqa: E402
    EnrollmentResult,
    EnrollmentSession,
    EnrollmentUpdate,
)
from facekey.core.face_analyzer import FaceAnalyzer  # noqa: E402
from facekey.core.frame_features import FrameFeatures  # noqa: E402
from facekey.core.fusion import Decision, decide  # noqa: E402
from facekey.core.identity import (  # noqa: E402
    FaceEmbedder,
    FaceEmbedding,
    TemplateBuilder,
    cosine_similarity,
    is_same_person,
)
from facekey.core.signature import ActionProfile, activation_thresholds  # noqa: E402
from facekey.core.verifier import (  # noqa: E402
    ChallengeVerifier,
    VerifierResult,
    VerifierUpdate,
)

WINDOW = "FaceKey live debug (q to quit)"
PANEL_WIDTH = 380
ROW_HEIGHT = 58
ACTIONS_TOP = 112
"""y where the action rows start (above: status line and identity block)."""
FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colors
GREY = (140, 140, 140)
GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)
RED = (60, 60, 230)
DARK = (30, 30, 30)


class Embedder(Protocol):
    """Anything that can embed faces (the real FaceEmbedder or a test fake)."""

    def embed_all(self, image_bgr: np.ndarray) -> list[FaceEmbedding]:
        """All faces in the image, largest first."""
        ...


class IdentityMonitor:
    """Live identity state: template capture, then periodic similarity checks."""

    def __init__(self, embedder: Embedder, settings: Settings) -> None:
        """Start with no template; checks run every ``identity_check_every_n_frames``."""
        self.embedder = embedder
        self.settings = settings
        self.builder: TemplateBuilder | None = None
        self.template: np.ndarray | None = None
        self.similarity: float | None = None
        self.n_faces = 0
        self._frame = 0

    @property
    def capturing(self) -> bool:
        """True while a template is being captured."""
        return self.builder is not None

    def start_capture(self) -> None:
        """Begin collecting ``enrollment_identity_frames`` embeddings for a new template."""
        self.builder = TemplateBuilder(self.settings.enrollment_identity_frames)
        self.template, self.similarity = None, None

    def clear(self) -> None:
        """Forget the template (and any capture in progress)."""
        self.builder, self.template, self.similarity = None, None, None

    def update(self, frame_bgr: np.ndarray) -> list[FaceEmbedding] | None:
        """Process one frame: add it to the capture, or re-check similarity every N frames.

        Returns the faces found when the model ran on this frame, else ``None``.
        """
        self._frame += 1
        if self.builder is not None:
            faces = self.embedder.embed_all(frame_bgr)
            self.n_faces = len(faces)
            if len(faces) == 1 and self.builder.add(faces[0].embedding):
                self.template, self.builder = self.builder.build(), None
            return faces
        if self.template is None or self._frame % self.settings.identity_check_every_n_frames:
            return None
        faces = self.embedder.embed_all(frame_bgr)
        self.n_faces = len(faces)
        self.similarity = cosine_similarity(faces[0].embedding, self.template) if faces else None
        return faces

    def is_match(self) -> bool:
        """True if the last similarity reached the identity threshold."""
        return self.similarity is not None and is_same_person(
            self.similarity, self.settings.identity_threshold
        )


class ChallengeSession:
    """One live challenge started from the debug window (dev only)."""

    SHOW_RESULT_S = 4.0
    """How long the verdict stays on screen."""

    def __init__(
        self,
        settings: Settings,
        template: np.ndarray | None,
        challenge: Challenge | None = None,
        profiles: Mapping[ActionId, ActionProfile] | None = None,
    ) -> None:
        """Create a random challenge over all six actions and its verifier.

        With the user's enrolled ``profiles`` it uses their personal thresholds and also
        makes the final decision.
        """
        self.settings = settings
        self.profiles = profiles
        self.decision: Decision | None = None
        self.challenge = challenge or generate_challenge(list(ActionId), settings, time.monotonic())
        self.verifier = ChallengeVerifier(
            self.challenge, settings, template, activation_thresholds(profiles or {})
        )
        self.update: VerifierUpdate | None = None
        self.finished_at: float | None = None

    def feed(self, features: FrameFeatures) -> VerifierUpdate:
        """Give one frame to the verifier; remember when it finished."""
        self.update = self.verifier.process(features)
        if self.update.finished and self.finished_at is None:
            self.finished_at = features.timestamp
            if self.profiles is not None and self.update.result is not None:
                self.decision = decide(self.update.result, self.profiles, self.settings)
        return self.update

    def done_showing(self, now: float) -> bool:
        """True once the verdict has been on screen long enough."""
        return self.finished_at is not None and now - self.finished_at > self.SHOW_RESULT_S


def with_identity(features: FrameFeatures, faces: list[FaceEmbedding] | None) -> FrameFeatures:
    """Attach the identity layer's embedding and face count to a frame (when it ran)."""
    if faces is None:
        return features
    return dataclasses.replace(
        features,
        embedding=faces[0].embedding if faces else None,
        identity_n_faces=len(faces),
    )


def describe_result(result: VerifierResult) -> str:
    """Multi-line console summary of a finished challenge (timings, peaks, reason)."""
    verdict = "PASSED" if result.passed else f"FAILED: {result.reason} ({result.detail})"
    lines = [f"Challenge {verdict} in {result.duration_s:.1f}s"]
    for step in result.steps:
        lines.append(
            f"  {step.action:<15} reaction {step.reaction_time_s * 1000:4.0f} ms  "
            f"peak {step.peak_score:.2f}  max conflict {step.max_conflict:.2f}"
        )
    if result.identity_similarities:
        lines.append(f"  identity similarity min {min(result.identity_similarities):.2f}")
    return "\n".join(lines)


def describe_decision(decision: Decision) -> str:
    """Multi-line console summary of the final decision and its scores."""
    lines = ["Decision: " + ("ACCEPTED" if decision.accepted else f"DENIED ({decision.reason})")]
    if decision.fused_score is not None:
        steps = " ".join(f"{s:.2f}" for s in decision.step_scores)
        lines.append(
            f"  fused {decision.fused_score:.2f} (identity {decision.identity_score:.2f}, "
            f"signature {decision.signature_score:.2f}; per step: {steps})"
        )
    return "\n".join(lines)


def describe_enrollment(result: EnrollmentResult) -> str:
    """Multi-line console summary of the calibrated profiles."""
    lines = ["Enrollment complete"]
    for action, p in result.profiles.items():
        lines.append(
            f"  {action:<15} activation threshold {p.activation_threshold:.2f}  "
            f"signature threshold {p.signature_threshold:.3f}  "
            f"reaction {p.reaction_time_s * 1000:4.0f} ms"
        )
    return "\n".join(lines)


def draw_enrollment_overlay(canvas: np.ndarray, view_width: int, update: EnrollmentUpdate) -> None:
    """Draw the enrollment instruction and progress over the top of the video."""
    cv2.rectangle(canvas, (0, 0), (view_width, 70), (0, 0, 0), -1)
    (w, _), _ = cv2.getTextSize(update.message, FONT, 0.9, 2)
    origin = (max(4, (view_width - w) // 2), 38)
    cv2.putText(canvas, update.message, origin, FONT, 0.9, WHITE, 2, cv2.LINE_AA)
    subtitle = f"enrolling {update.action or 'identity'}: {update.completed}/{update.required}"
    cv2.putText(canvas, subtitle, (12, 62), FONT, 0.5, GREY, 1, cv2.LINE_AA)


def draw_challenge_overlay(canvas: np.ndarray, view_width: int, session: ChallengeSession) -> None:
    """Draw the current prompt (or the verdict) in a band over the top of the video."""
    update = session.update
    cv2.rectangle(canvas, (0, 0), (view_width, 70), (0, 0, 0), -1)
    if update is None:
        title, subtitle, color = "Look at the camera", "", WHITE
    elif update.result is not None:
        result = update.result
        if session.decision is not None and result.passed and not session.decision.accepted:
            title, color = f"DENIED: {session.decision.reason}", RED
            subtitle = f"fused score {session.decision.fused_score:.2f}"
        elif result.passed:
            title, subtitle, color = "PASSED", f"{result.duration_s:.1f}s", GREEN
        else:
            title, subtitle, color = f"FAILED: {result.reason}", result.detail, RED
    else:
        title = update.message
        subtitle = f"step {min(update.step_index + 1, update.n_steps)}/{update.n_steps}"
        color = ORANGE if update.state == "ACTION" else WHITE
    (w, _), _ = cv2.getTextSize(title, FONT, 1.1, 2)
    cv2.putText(canvas, title, ((view_width - w) // 2, 38), FONT, 1.1, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (12, 62), FONT, 0.5, GREY, 1, cv2.LINE_AA)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open the webcam (DirectShow on Windows for fast start) at the requested size."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def bar_color(action: ActionId, scores: dict[ActionId, float], settings: Settings) -> tuple:
    """Pick the bar color from the score, threshold and specificity check."""
    if scores[action] < settings.activation_threshold_min:
        return GREY
    if is_specific(action, scores, settings.specificity_max_conflict):
        return GREEN
    return ORANGE


def draw_bar(panel: np.ndarray, y: int, value: float, color: tuple, ticks: tuple = ()) -> None:
    """Draw a horizontal 0..1 bar at height ``y`` with optional (level, color) ticks."""
    x0, x1 = 12, PANEL_WIDTH - 60
    cv2.rectangle(panel, (x0, y), (x1, y + 16), DARK, -1)
    fill = x0 + int((x1 - x0) * min(1.0, max(0.0, value)))
    cv2.rectangle(panel, (x0, y), (fill, y + 16), color, -1)
    for level, tick_color in ticks:
        tick = x0 + int((x1 - x0) * level)
        cv2.line(panel, (tick, y - 4), (tick, y + 20), tick_color, 1)
    cv2.putText(panel, f"{value:.2f}", (x1 + 6, y + 14), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_action_row(
    panel: np.ndarray,
    y: int,
    action: ActionId,
    scores: dict[ActionId, float],
    features: FrameFeatures,
    settings: Settings,
    show_raw: bool,
) -> None:
    """Draw one action's name, score bar, threshold markers and optional raw values."""
    cv2.putText(panel, action.value, (12, y + 16), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    ticks = ((settings.neutral_max_activation, WHITE), (settings.activation_threshold_min, RED))
    draw_bar(panel, y + 24, scores[action], bar_color(action, scores, settings), ticks)
    if show_raw:
        raw = "  ".join(
            f"{name}={features.blendshapes.get(name, 0.0):.2f}"
            for name in ACTIONS[action].blendshapes
        )
        cv2.putText(panel, raw, (12, y + 54), FONT, 0.3, GREY, 1, cv2.LINE_AA)


def draw_identity(panel: np.ndarray, identity: IdentityMonitor | None, settings: Settings) -> None:
    """Draw the identity block: capture progress or the live similarity bar."""
    y = 52
    if identity is None:
        text, color = "identity: disabled (--no-identity)", GREY
    elif identity.builder is not None:
        b = identity.builder
        text, color = f"capturing template {b.count}/{b.target_count} - look at camera", ORANGE
    elif identity.template is None:
        text, color = "identity: press 'e' to capture a template", GREY
    elif identity.similarity is None:
        text, color = f"identity: no face ({identity.n_faces} found)", RED
    else:
        verdict = "MATCH" if identity.is_match() else "NO MATCH"
        text, color = (
            f"identity: {verdict}  (faces: {identity.n_faces})",
            (GREEN if identity.is_match() else RED),
        )
    cv2.putText(panel, text, (12, y + 14), FONT, 0.5, color, 1, cv2.LINE_AA)
    if identity is not None and identity.similarity is not None:
        draw_bar(panel, y + 26, identity.similarity, color, ((settings.identity_threshold, RED),))


def draw_panel(
    height: int,
    features: FrameFeatures,
    fps: float,
    settings: Settings,
    show_raw: bool,
    identity: IdentityMonitor | None = None,
) -> np.ndarray:
    """Build the side panel: status line, identity block and one bar per action."""
    rows_height = ACTIONS_TOP + ROW_HEIGHT * len(ACTIONS)
    panel = np.full((max(height, rows_height), PANEL_WIDTH, 3), 15, np.uint8)
    face_color = GREEN if features.has_single_face else RED
    status = f"faces: {features.n_faces}   fps: {fps:4.1f}"
    cv2.putText(panel, status, (12, 26), FONT, 0.6, face_color, 1, cv2.LINE_AA)
    draw_identity(panel, identity, settings)
    if not features.has_face:
        cv2.putText(panel, "no face detected", (12, ACTIONS_TOP + 20), FONT, 0.6, RED, 1)
        return panel
    scores = score_all(features.blendshapes)
    for i, action in enumerate(ACTIONS):
        y = ACTIONS_TOP + i * ROW_HEIGHT
        draw_action_row(panel, y, action, scores, features, settings, show_raw)
    return panel


def compose(frame_bgr: np.ndarray, panel: np.ndarray, mirror: bool) -> np.ndarray:
    """Put the (optionally mirrored) camera image and the panel side by side."""
    view = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
    canvas = np.zeros(
        (max(panel.shape[0], view.shape[0]), view.shape[1] + PANEL_WIDTH, 3), np.uint8
    )
    canvas[: view.shape[0], : view.shape[1]] = view
    canvas[: panel.shape[0], view.shape[1] :] = panel
    return canvas


def run(camera: int, width: int, height: int, use_identity: bool) -> None:
    """Main loop: capture → analyze → draw, until the user quits."""
    settings = get_settings()
    identity = None
    if use_identity:
        print("Loading face recognition model (first run downloads ~300 MB)...")
        identity = IdentityMonitor(FaceEmbedder.from_settings(settings), settings)
    cap = open_camera(camera, width, height)
    show_raw, mirror = False, True
    session: ChallengeSession | None = None
    enrollment: EnrollmentSession | None = None
    enroll_update: EnrollmentUpdate | None = None
    profiles: Mapping[ActionId, ActionProfile] | None = None
    fps, last = 0.0, time.monotonic()
    try:
        with FaceAnalyzer.from_settings(settings) as analyzer:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("Camera stopped delivering frames")
                now = time.monotonic()
                # Analyze the unmirrored frame (what the backend will receive).
                features = analyzer.analyze_bgr(frame, now)
                if identity is not None:
                    features = with_identity(features, identity.update(frame))
                if session is not None:
                    update = session.feed(features)
                    if update.finished and session.finished_at == now:
                        print(describe_result(update.result))
                        if session.decision is not None:
                            print(describe_decision(session.decision))
                    if session.done_showing(now):
                        session = None
                if enrollment is not None:
                    enroll_update = enrollment.process(features)
                    if enroll_update.rep_failure is not None:
                        print(f"Repetition failed: {enroll_update.rep_failure}")
                    if enroll_update.result is not None:
                        profiles = enroll_update.result.profiles
                        if identity is not None:
                            identity.template = enroll_update.result.identity_template
                        print(describe_enrollment(enroll_update.result))
                    elif enroll_update.finished:
                        print(f"Enrollment failed: {enroll_update.failure} {enroll_update.action}")
                    if enroll_update.finished:
                        enrollment, enroll_update = None, None
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                panel = draw_panel(frame.shape[0], features, fps, settings, show_raw, identity)
                canvas = compose(frame, panel, mirror)
                if session is not None:
                    draw_challenge_overlay(canvas, frame.shape[1], session)
                if enroll_update is not None:
                    draw_enrollment_overlay(canvas, frame.shape[1], enroll_update)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("b"):
                    show_raw = not show_raw
                if key == ord("m"):
                    mirror = not mirror
                if enrollment is not None:
                    continue  # no other capture or challenge while enrolling
                if identity is not None and key in (ord("e"), ord("x")):
                    profiles = None  # a signature belongs to the template it was enrolled with
                    if key == ord("e"):
                        identity.start_capture()
                    else:
                        identity.clear()
                if key == ord("s") and session is None:
                    if identity is None:
                        print("Enrollment needs face recognition (run without --no-identity).")
                    else:
                        profiles = None
                        identity.start_capture()  # embeds every frame during the capture
                        enrollment = EnrollmentSession(list(ActionId), settings)
                        print("Enrollment started: look at the camera with a relaxed face")
                if key == ord("c") and session is None:
                    if identity is not None and identity.template is None:
                        print("Capture an identity template first (press 'e').")
                    else:
                        template = identity.template if identity is not None else None
                        session = ChallengeSession(settings, template, profiles=profiles)
                        print(f"Challenge started (nonce {session.challenge.nonce[:8]}...)")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and start the live view."""
    parser = argparse.ArgumentParser(description="FaceKey live action/identity viewer")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--no-identity", action="store_true", help="skip face recognition (faster start)"
    )
    args = parser.parse_args(argv)
    run(args.camera, args.width, args.height, use_identity=not args.no_identity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
