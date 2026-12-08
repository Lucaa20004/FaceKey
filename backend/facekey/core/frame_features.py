"""Per-frame features: the only thing the verification logic ever sees.

A camera frame is turned into a :class:`FrameFeatures` (numbers only) as early as
possible and the image is then discarded. Everything downstream (actions, verifier,
signature) works on these features, which also makes it testable with synthetic data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

#: The 52 blendshape names MediaPipe Face Landmarker outputs (ARKit names, without
#: ``tongueOut``, plus MediaPipe's ``_neutral``). Used to catch typos in actions.py.
BLENDSHAPE_NAMES: frozenset[str] = frozenset(
    {
        "_neutral",
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight",
        "mouthClose",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthFunnel",
        "mouthLeft",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthPucker",
        "mouthRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "noseSneerLeft",
        "noseSneerRight",
    }
)


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    """Numerical features extracted from one camera frame (no image data).

    Attributes:
        timestamp: Capture time in seconds from a monotonic clock. In the product this
            is the SERVER's receive time, never a time reported by the client.
        n_faces: Number of faces MediaPipe detected in the frame.
        blendshapes: Blendshape scores (0..1) of the primary (largest) face;
            empty when MediaPipe found no face. Read-only.
        embedding: L2-normalized identity embedding of the primary face, on frames
            where the identity layer ran (every Nth frame). Read-only.
        identity_n_faces: Number of faces InsightFace found, on the same frames as
            ``embedding`` (``None`` when identity did not run on this frame).
    """

    timestamp: float
    n_faces: int
    blendshapes: Mapping[str, float] = field(default_factory=dict)
    embedding: np.ndarray | None = None
    identity_n_faces: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields and freeze the blendshape mapping and embedding."""
        if self.n_faces < 0 or (self.identity_n_faces is not None and self.identity_n_faces < 0):
            raise ValueError("face counts must be >= 0")
        if self.n_faces == 0 and self.blendshapes:
            raise ValueError("blendshapes must be empty when no face is detected")
        # Copy + read-only view so features cannot be altered after creation.
        object.__setattr__(self, "blendshapes", MappingProxyType(dict(self.blendshapes)))
        if self.embedding is not None:
            if self.face_count == 0:
                raise ValueError("embedding must be None when no face is detected")
            emb = np.array(self.embedding, dtype=np.float32)  # private copy
            if emb.ndim != 1 or emb.size == 0:
                raise ValueError("embedding must be a non-empty 1-D vector")
            emb.flags.writeable = False
            object.__setattr__(self, "embedding", emb)

    @property
    def face_count(self) -> int:
        """Faces visible: the higher of MediaPipe's and InsightFace's counts.

        MediaPipe misses small, distant faces that InsightFace finds, so taking the
        maximum makes the single-face check harder to fool.
        """
        return max(self.n_faces, self.identity_n_faces or 0)

    @property
    def has_face(self) -> bool:
        """True if at least one face is visible."""
        return self.face_count > 0

    @property
    def has_single_face(self) -> bool:
        """True if exactly one face is visible (required during a challenge)."""
        return self.face_count == 1
