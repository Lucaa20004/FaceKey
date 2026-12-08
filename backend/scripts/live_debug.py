"""Live webcam window showing facial-action scores and identity similarity, for tuning.

Dev tool only. Frames are analyzed in memory and shown on screen; nothing is saved.
The identity template captured with ``e`` lives in memory only and is lost on exit.

Usage (from ``backend/``)::

    uv run python scripts/live_debug.py [--camera 0] [--width 640] [--height 480]
                                        [--no-identity]

Keys: ``q``/``Esc`` quit · ``e`` capture an identity template · ``x`` clear it ·
``b`` show raw blendshape values · ``m`` toggle mirroring.

Action bars: grey = below the minimum activation threshold, green = above it with
conflicting actions low, orange = above it but a conflicting action is also high
(would fail the specificity check). The white tick marks the neutral level.

Identity bar: cosine similarity between the current face and the captured template,
green when it reaches ``identity_threshold`` (red tick), red below it. It is updated
every ``identity_check_every_n_frames`` frames, like the real verifier will do.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.config import Settings, get_settings  # noqa: E402
from facekey.core.actions import ACTIONS, ActionId, is_specific, score_all  # noqa: E402
from facekey.core.face_analyzer import FaceAnalyzer  # noqa: E402
from facekey.core.frame_features import FrameFeatures  # noqa: E402
from facekey.core.identity import (  # noqa: E402
    FaceEmbedder,
    FaceEmbedding,
    TemplateBuilder,
    cosine_similarity,
    is_same_person,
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

    def update(self, frame_bgr: np.ndarray) -> None:
        """Process one frame: add it to the capture, or re-check similarity every N frames."""
        self._frame += 1
        if self.builder is not None:
            faces = self.embedder.embed_all(frame_bgr)
            self.n_faces = len(faces)
            if len(faces) == 1 and self.builder.add(faces[0].embedding):
                self.template, self.builder = self.builder.build(), None
            return
        if self.template is None or self._frame % self.settings.identity_check_every_n_frames:
            return
        faces = self.embedder.embed_all(frame_bgr)
        self.n_faces = len(faces)
        self.similarity = cosine_similarity(faces[0].embedding, self.template) if faces else None

    def is_match(self) -> bool:
        """True if the last similarity reached the identity threshold."""
        return self.similarity is not None and is_same_person(
            self.similarity, self.settings.identity_threshold
        )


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
                    identity.update(frame)
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                panel = draw_panel(frame.shape[0], features, fps, settings, show_raw, identity)
                cv2.imshow(WINDOW, compose(frame, panel, mirror))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("b"):
                    show_raw = not show_raw
                if key == ord("m"):
                    mirror = not mirror
                if identity is not None and key == ord("e"):
                    identity.start_capture()
                if identity is not None and key == ord("x"):
                    identity.clear()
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
