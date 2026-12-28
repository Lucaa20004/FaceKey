"""Technical checks right after a recording, while it can still be repeated.

They look at the recording only, never at whether the person was accepted. Repeating
recordings because of their outcome would falsify the results.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import FaceEmbedding
from research.dataset import Kind, Session
from research.replay import Status, replay_challenge, replay_enrollment


def timing_problems(timestamps: Sequence[float], settings: Settings) -> list[str]:
    """Slow or stalled video."""
    if len(timestamps) < 2:
        return ["The recording is empty."]
    gaps = np.diff(timestamps)
    problems = []
    fps = 1 / float(np.median(gaps))
    if fps < settings.research_min_fps:
        problems.append(f"Only {fps:.0f} images per second. Close other programs.")
    if gaps.max() > settings.max_frame_gap_s:
        problems.append(f"The video stopped for {gaps.max():.1f} s.")
    return problems


def image_problems(
    images: Sequence[np.ndarray],
    faces: Sequence[Sequence[FaceEmbedding]],
    conditions: Mapping[str, str],
    settings: Settings,
) -> list[str]:
    """Dark picture or small face, unless that is what is being tested."""
    problems = []
    brightness = float(np.median([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).mean() for i in images]))
    if conditions.get("light") != "dim" and brightness < settings.research_min_brightness:
        problems.append(f"The picture is dark ({brightness:.0f} of 255).")
    heights = [
        (found[0].bbox[3] - found[0].bbox[1]) / image.shape[0]
        for image, found in zip(images, faces, strict=True)
        if found
    ]
    if not heights:
        problems.append("No face was found in the samples.")
    elif conditions.get("distance") != "far":
        height = float(np.median(heights))
        if height < settings.research_min_face_height:
            problems.append(f"The face is small ({height:.0%} of the picture). Move closer.")
    return problems


def replay_problems(
    session: Session,
    features: Sequence[FrameFeatures],
    settings: Settings,
    thresholds: Mapping[ActionId, float],
) -> list[str]:
    """Check that the evaluation will be able to use this recording."""
    if session.kind is Kind.CALIBRATION:
        seen = float(np.mean([bool(f.blendshapes) for f in features]))
        return [] if seen >= 0.9 else [f"The face was visible in only {seen:.0%} of the images."]
    if session.kind is Kind.ENROLL:
        status = replay_enrollment(session, features, settings).status
    else:
        status = replay_challenge(session, features, settings, None, thresholds).status
    if status is Status.OK:
        return []
    return [f"The evaluation cannot use this recording ({status})."]
