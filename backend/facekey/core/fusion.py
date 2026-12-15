"""Final decision: hard challenge gate, then a weighted identity + signature score.

A failed challenge is always a denial, whatever the other scores are. If it passed::

    fused = w_id · identity_score + w_sig · signature_score   (must be ≥ fusion_threshold)

Both inputs are first put on the same 0..1 scale, where 0.5 means "exactly at that
layer's own threshold". A raw cosine similarity cannot be used directly: two images of
the same person typically score far below 1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.signature import ActionProfile, score_steps
from facekey.core.verifier import FailureReason, VerifierResult


class DenialReason(StrEnum):
    """Why access was denied."""

    CHALLENGE_FAILED = "CHALLENGE_FAILED"
    """The challenge gate failed (see ``Decision.challenge_failure``)."""
    LOW_SCORE = "LOW_SCORE"
    """The challenge passed but the fused score is too low."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one authentication attempt (scores are None if the gate failed)."""

    accepted: bool
    reason: DenialReason | None = None
    challenge_failure: FailureReason | None = None
    identity_score: float | None = None
    signature_score: float | None = None
    """Mean of ``step_scores``."""
    fused_score: float | None = None
    step_scores: tuple[float, ...] = ()
    """Signature score of each challenge step, in order."""


def similarity_to_score(similarity: float, settings: Settings) -> float:
    """Map cosine similarity to 0..1: ``identity_threshold`` → 0.5, full match → 1."""
    span = settings.identity_full_similarity - settings.identity_threshold
    return min(1.0, max(0.0, 0.5 + 0.5 * (similarity - settings.identity_threshold) / span))


def fuse(identity_score: float, signature_score: float, settings: Settings) -> float:
    """Weighted sum of the two layer scores."""
    return (
        settings.fusion_weight_identity * identity_score
        + settings.fusion_weight_signature * signature_score
    )


def decide(
    result: VerifierResult, profiles: Mapping[ActionId, ActionProfile], settings: Settings
) -> Decision:
    """Accept or deny an attempt from the verifier's result and the user's profiles.

    Raises:
        ValueError: if a passed result has no steps or identity checks, or an action
            that was never enrolled. These are caller bugs and must never grant access.
    """
    if not result.passed:
        return Decision(
            accepted=False,
            reason=DenialReason.CHALLENGE_FAILED,
            challenge_failure=result.reason,
        )
    if not result.steps or not result.identity_similarities:
        raise ValueError("a passed challenge must contain steps and identity checks")
    identity = similarity_to_score(float(np.mean(result.identity_similarities)), settings)
    step_scores = score_steps(result.steps, profiles, settings)
    signature = float(np.mean(step_scores))
    fused = fuse(identity, signature, settings)
    accepted = fused >= settings.fusion_threshold
    return Decision(
        accepted=accepted,
        reason=None if accepted else DenialReason.LOW_SCORE,
        identity_score=identity,
        signature_score=signature,
        fused_score=fused,
        step_scores=step_scores,
    )
