"""WebSocket ``/ws/auth``: random challenge, then the final decision.

See ``streaming.py`` for the protocol. The client only ever learns the CURRENT
instruction, never the following ones, and no scores (they would tell an attacker how
close an attempt was) unless the server runs in debug mode.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress

from fastapi import APIRouter, WebSocket

from facekey.api.errors import StreamError
from facekey.api.runtime import Runtime
from facekey.api.streaming import FrameStream, receive_start, serve
from facekey.core.challenge import generate_challenge
from facekey.core.fusion import Decision, decide
from facekey.core.signature import activation_thresholds
from facekey.core.verifier import (
    ChallengeVerifier,
    VerifierResult,
    VerifierState,
    VerifierUpdate,
)
from facekey.storage.repository import Repository, StoredEnrollment, UserNotFoundError

router = APIRouter()

#: Logged when the client leaves after the challenge has been revealed.
ABORTED = "ABORTED"


def status_message(update: VerifierUpdate, *, debug: bool) -> dict:
    """What the client is told after a frame."""
    message = {
        "type": "status",
        "state": update.state,
        "message": update.message,
        "step": update.step_index,
        "steps": update.n_steps,
        "prompt_started": update.prompt_started,
    }
    if debug:
        message["scores"] = None if update.scores is None else dict(update.scores)
    return message


def result_message(
    result: VerifierResult, decision: Decision, locked_for_s: float, *, debug: bool
) -> dict:
    """The final answer for the client."""
    message = {
        "type": "result",
        "accepted": decision.accepted,
        "reason": decision.reason,
        "challenge_failure": decision.challenge_failure,
        "message": "Verified" if decision.accepted else "Verification failed",
        "locked_for_s": round(locked_for_s, 1),
    }
    if debug:
        message["debug"] = {
            "detail": result.detail,
            "identity_score": decision.identity_score,
            "signature_score": decision.signature_score,
            "fused_score": decision.fused_score,
            "step_scores": decision.step_scores,
        }
    return message


def record(repository: Repository, user_id: str, result: VerifierResult, d: Decision) -> float:
    """Log the attempt (numbers only) and return how long the user is now locked out."""
    scores = d.step_scores or (None,) * len(result.steps)
    return repository.record_face_attempt(
        user_id,
        accepted=d.accepted,
        reason=d.challenge_failure or d.reason,
        duration_s=result.duration_s,
        identity_score=d.identity_score,
        signature_score=d.signature_score,
        fused_score=d.fused_score,
        steps=[
            {
                "action": step.action,
                "reaction_time_s": step.reaction_time_s,
                "peak_score": step.peak_score,
                "signature_score": score,
            }
            for step, score in zip(result.steps, scores, strict=True)
        ],
    )


async def run_challenge(
    ws: WebSocket,
    runtime: Runtime,
    frames: FrameStream,
    user_id: str,
    enrollment: StoredEnrollment,
    transfer_id: str | None = None,
) -> None:
    """Issue one challenge, verify it and report the decision.

    Once the first instruction has been shown the attempt counts, however it ends.
    Otherwise an attacker could disconnect whenever the challenge is inconvenient and
    try again until a sequence comes up that they have prepared.
    """
    settings = runtime.settings
    challenge = generate_challenge(list(enrollment.profiles), settings, runtime.clock())
    verifier = ChallengeVerifier(
        challenge,
        settings,
        enrollment.identity_template,
        activation_thresholds(enrollment.profiles),
    )
    await ws.send_json(
        {
            "type": "ready",
            "steps": len(challenge.steps),
            "expires_in_s": settings.challenge_expiry_s,
            "step_window_s": settings.challenge_step_window_s,
        }
    )
    revealed = recorded = False
    try:
        while True:
            identifying = verifier.state is VerifierState.IDENTIFYING
            update = verifier.process(await frames.next(embed=identifying))
            if update.result is not None:
                break
            revealed = revealed or update.prompt_started
            await ws.send_json(status_message(update, debug=settings.debug))
        decision = decide(update.result, enrollment.profiles, settings)
        recorded = True
        locked_for_s = await asyncio.to_thread(
            record, runtime.repository, user_id, update.result, decision
        )
    finally:
        if revealed and not recorded:
            # Not awaited: must also run when this task is being cancelled.
            with suppress(UserNotFoundError):
                runtime.repository.record_face_attempt(user_id, accepted=False, reason=ABORTED)
    # Only now, with the attempt safely logged, is the result sent.
    message = result_message(update.result, decision, locked_for_s, debug=settings.debug)
    if decision.accepted and transfer_id is not None:
        message["approval"] = runtime.approvals.issue(user_id, transfer_id)
    await ws.send_json(message)


async def authenticate(ws: WebSocket, runtime: Runtime) -> None:
    """Check that the user may try, load their templates and run one challenge."""
    start = await receive_start(ws, runtime.settings.ws_start_timeout_s)
    repository = await asyncio.to_thread(lambda: runtime.repository)
    user = await asyncio.to_thread(repository.get_user, start.username)
    with runtime.claim_stream(user.id):
        await asyncio.to_thread(repository.require_face_unlocked, user.id)
        enrollment = await asyncio.to_thread(repository.load_enrollment, user.id)
        if enrollment is None:
            raise StreamError("NOT_ENROLLED", "This user has not enrolled their face yet")
        async with FrameStream(ws, runtime) as frames:
            await run_challenge(ws, runtime, frames, user.id, enrollment, start.transfer_id)


@router.websocket("/ws/auth")
async def ws_auth(ws: WebSocket) -> None:
    """Authenticate a user by face, random challenge and expression signature."""
    await serve(ws, authenticate)
