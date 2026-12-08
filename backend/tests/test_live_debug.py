"""Tests for the drawing helpers of scripts/live_debug.py (no camera, no window)."""

import importlib.util
from pathlib import Path

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId, score_all
from facekey.core.frame_features import FrameFeatures
from tests.synthetic import neutral, pose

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
