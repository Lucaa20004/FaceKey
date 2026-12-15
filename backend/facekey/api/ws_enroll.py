"""WebSocket ``/ws/enroll``: guided enrollment (see ``streaming.py`` for the protocol).

Requires the PIN: otherwise anybody at the computer could replace a user's face with
their own. Nothing is stored unless the whole enrollment succeeds.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket

from facekey.api.runtime import Runtime
from facekey.api.streaming import FrameStream, receive_start, serve
from facekey.core.enrollment import EnrollmentPhase, EnrollmentSession, EnrollmentUpdate
from facekey.storage.repository import WrongPinError, enabled_actions

router = APIRouter()


def status_message(update: EnrollmentUpdate) -> dict:
    """What the client is told after a frame."""
    return {
        "type": "status",
        "phase": update.phase,
        "message": update.message,
        "action": update.action,
        "completed": update.completed,
        "required": update.required,
        "prompt_started": update.prompt_started,
        "rep_failure": update.rep_failure,
    }


async def enroll(ws: WebSocket, runtime: Runtime) -> None:
    """Check the PIN, run the enrollment and store its result."""
    start = await receive_start(ws, runtime.settings.ws_start_timeout_s)
    if start.pin is None:
        raise WrongPinError
    repository = await asyncio.to_thread(lambda: runtime.repository)
    user = await asyncio.to_thread(repository.check_pin, start.username, start.pin)
    actions = enabled_actions(user) if start.actions is None else start.actions
    session = EnrollmentSession(actions, runtime.settings)

    with runtime.claim_stream(user.id):
        async with FrameStream(ws, runtime) as frames:
            await ws.send_json({"type": "ready", "actions": session.actions})
            while True:
                capturing = session.phase is EnrollmentPhase.IDENTITY
                update = session.process(await frames.next(embed=capturing))
                if update.finished:
                    break
                await ws.send_json(status_message(update))
        if update.result is not None:
            await asyncio.to_thread(repository.save_enrollment, user.id, update.result)
    await ws.send_json(
        {
            "type": "result",
            "success": update.result is not None,
            "failure": update.failure,
            "action": update.action,
            "message": update.message,
        }
    )


@router.websocket("/ws/enroll")
async def ws_enroll(ws: WebSocket) -> None:
    """Enroll a user's face and expression signature."""
    await serve(ws, enroll)
