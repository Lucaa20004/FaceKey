"""Live webcam window showing each facial action's score, for hand tuning.

Dev tool only. Frames are analyzed in memory and shown on screen; nothing is saved.

Usage (from ``backend/``)::

    uv run python scripts/live_debug.py [--camera 0] [--width 640] [--height 480]

Keys: ``q``/``Esc`` quit · ``b`` show raw blendshape values · ``m`` toggle mirroring.

Bar colors: grey = below the minimum activation threshold, green = above it with
conflicting actions low, orange = above it but a conflicting action is also high
(would fail the specificity check). The white tick marks the neutral level.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.config import Settings, get_settings  # noqa: E402
from facekey.core.actions import ACTIONS, ActionId, is_specific, score_all  # noqa: E402
from facekey.core.face_analyzer import FaceAnalyzer  # noqa: E402
from facekey.core.frame_features import FrameFeatures  # noqa: E402

WINDOW = "FaceKey live debug (q to quit)"
PANEL_WIDTH = 380
ROW_HEIGHT = 58
FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colors
GREY = (140, 140, 140)
GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)
RED = (60, 60, 230)
DARK = (30, 30, 30)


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
    score = scores[action]
    x0, x1 = 12, PANEL_WIDTH - 60
    cv2.putText(panel, action.value, (x0, y + 16), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (x0, y + 24), (x1, y + 40), DARK, -1)
    fill = x0 + int((x1 - x0) * score)
    cv2.rectangle(panel, (x0, y + 24), (fill, y + 40), bar_color(action, scores, settings), -1)
    for level, color in (
        (settings.neutral_max_activation, WHITE),
        (settings.activation_threshold_min, RED),
    ):
        tick = x0 + int((x1 - x0) * level)
        cv2.line(panel, (tick, y + 20), (tick, y + 44), color, 1)
    cv2.putText(panel, f"{score:.2f}", (x1 + 6, y + 38), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    if show_raw:
        raw = "  ".join(
            f"{name}={features.blendshapes.get(name, 0.0):.2f}"
            for name in ACTIONS[action].blendshapes
        )
        cv2.putText(panel, raw, (x0, y + 54), FONT, 0.3, GREY, 1, cv2.LINE_AA)


def draw_panel(
    height: int, features: FrameFeatures, fps: float, settings: Settings, show_raw: bool
) -> np.ndarray:
    """Build the side panel: status line plus one bar per action."""
    panel = np.full((max(height, 60 + ROW_HEIGHT * len(ACTIONS)), PANEL_WIDTH, 3), 15, np.uint8)
    face_color = GREEN if features.has_single_face else RED
    status = f"faces: {features.n_faces}   fps: {fps:4.1f}"
    cv2.putText(panel, status, (12, 26), FONT, 0.6, face_color, 1, cv2.LINE_AA)
    if not features.has_face:
        cv2.putText(panel, "no face detected", (12, 60), FONT, 0.6, RED, 1, cv2.LINE_AA)
        return panel
    scores = score_all(features.blendshapes)
    for i, action in enumerate(ACTIONS):
        draw_action_row(panel, 44 + i * ROW_HEIGHT, action, scores, features, settings, show_raw)
    return panel


def compose(frame_bgr: np.ndarray, panel: np.ndarray, mirror: bool) -> np.ndarray:
    """Put the (optionally mirrored) camera image and the panel side by side."""
    view = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
    canvas = np.zeros((panel.shape[0], view.shape[1] + PANEL_WIDTH, 3), np.uint8)
    canvas[: view.shape[0], : view.shape[1]] = view
    canvas[:, view.shape[1] :] = panel
    return canvas


def run(camera: int, width: int, height: int) -> None:
    """Main loop: capture → analyze → draw, until the user quits."""
    settings = get_settings()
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
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                panel = draw_panel(frame.shape[0], features, fps, settings, show_raw)
                cv2.imshow(WINDOW, compose(frame, panel, mirror))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("b"):
                    show_raw = not show_raw
                if key == ord("m"):
                    mirror = not mirror
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and start the live view."""
    parser = argparse.ArgumentParser(description="FaceKey live action-score viewer")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args(argv)
    run(args.camera, args.width, args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
