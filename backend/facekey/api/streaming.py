"""Shared WebSocket plumbing for ``/ws/enroll`` and ``/ws/auth``.

Protocol::

    client → {"type": "start", "username": ..., ...}     (JSON text, once)
    server → {"type": "ready", ...}                      (models loaded, send frames now)
    client → JPEG bytes                                  (binary, repeatedly)
    server → {"type": "status", "message": ..., ...}     (after every processed frame)
    server → {"type": "result", ...}                     (final, then the server closes)
    server → {"type": "error", "code": ..., ...}         (instead, if something is wrong)

The client sends nothing but frames: time stamps are taken from the server's clock when
a frame arrives. If frames arrive faster than they can be analyzed, only the newest one
is kept, so the analysis never lags behind the camera.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from types import TracebackType
from typing import Literal

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from facekey.api.errors import KNOWN_ERRORS, StreamError, to_client_error
from facekey.api.frames import FrameProcessor
from facekey.api.runtime import Runtime
from facekey.core.actions import ActionId
from facekey.core.frame_features import FrameFeatures

#: WebSocket close codes: normal end, and "policy violation" for refused clients.
CLOSE_OK = 1000
CLOSE_REFUSED = 1008


class StartMessage(BaseModel):
    """The client's first message. Unknown fields are refused."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["start"]
    username: str = Field(max_length=64)
    pin: str | None = Field(None, max_length=64)
    """Required for enrollment."""
    actions: list[ActionId] | None = None
    """Enrollment only: replaces the user's enabled actions."""
    transfer_id: str | None = Field(None, max_length=64)
    """Authentication only: the demo transfer that success should approve."""


def origin_allowed(ws: WebSocket, allowed: list[str]) -> bool:
    """Check the browser's Origin header.

    CORS does not cover WebSockets: without this check any web page the user visits
    could talk to the local backend. Programs other than browsers send no Origin.
    """
    origin = ws.headers.get("origin")
    return origin is None or origin in allowed


async def receive_start(ws: WebSocket, timeout_s: float) -> StartMessage:
    """Wait for and validate the first message."""
    try:
        message = await asyncio.wait_for(ws.receive(), timeout_s)
    except TimeoutError:
        raise StreamError("TIMEOUT", "No start message received") from None
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", CLOSE_OK))
    try:
        return StartMessage.model_validate_json(message.get("text") or "")
    except ValidationError:
        raise StreamError("BAD_START", "Invalid start message") from None


class FrameStream:
    """Receives the client's frames and turns them into features.

    Use as ``async with``: it loads the models on entry and releases them on exit. All
    image work happens in one thread of its own, so the server stays responsive.
    """

    def __init__(self, ws: WebSocket, runtime: Runtime) -> None:
        """Prepare a stream on an accepted WebSocket."""
        self._ws = ws
        self._runtime = runtime
        self._settings = runtime.settings
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frames")
        self._processor: FrameProcessor | None = None
        self._reader: asyncio.Task[None] | None = None
        self._latest: tuple[bytes, float] | None = None
        self._arrived = asyncio.Event()
        self._frame_index = 0
        self._last_embed_ts = float("-inf")

    async def _run(self, function: Callable, *args: object, **kwargs: object):  # noqa: ANN202
        """Run blocking work in this stream's thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: function(*args, **kwargs))

    async def __aenter__(self) -> FrameStream:
        """Load the models and start listening for frames."""
        try:
            self._processor = await self._run(self._runtime.processor_factory)
        except BaseException:
            self._executor.shutdown(wait=False)
            raise
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop listening and release the models."""
        if self._reader is not None:
            self._reader.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._processor is not None:
            self._executor.submit(self._processor.close)
        self._executor.shutdown(wait=False)

    async def _read(self) -> None:
        """Keep only the newest frame; ends with an exception when the stream ends."""
        try:
            while True:
                message = await self._ws.receive()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(message.get("code", CLOSE_OK))
                data = message.get("bytes")
                if data is None:
                    raise StreamError("BAD_FRAME", "Only binary JPEG frames are accepted")
                if len(data) > self._settings.ws_max_frame_bytes:
                    raise StreamError("FRAME_TOO_LARGE", "The image is too large")
                self._latest = (data, self._runtime.clock())
                self._arrived.set()
        finally:
            self._arrived.set()  # wake up next() so it sees the error

    def _needs_embedding(self, timestamp: float) -> bool:
        """Every Nth frame, or earlier if the computer only manages few frames."""
        every_n = self._frame_index % self._settings.identity_check_every_n_frames == 0
        return every_n or timestamp - self._last_embed_ts > self._settings.identity_max_gap_s / 2

    async def next(self, *, embed: bool = False) -> FrameFeatures:
        """Features of the next frame; ``embed`` forces face recognition on it.

        Raises:
            WebSocketDisconnect: the client is gone.
            StreamError: the client sent something unacceptable, or nothing for too long.
        """
        if self._reader is None or self._processor is None:
            raise RuntimeError("use FrameStream with 'async with'")
        try:
            await asyncio.wait_for(self._arrived.wait(), self._settings.ws_idle_timeout_s)
        except TimeoutError:
            raise StreamError("TIMEOUT", "No more frames received") from None
        if self._reader.done():
            self._reader.result()  # raises the reason
        if self._latest is None:
            raise RuntimeError("woken up without a frame")
        (data, timestamp), self._latest = self._latest, None
        self._arrived.clear()
        embed = embed or self._needs_embedding(timestamp)
        self._frame_index += 1
        if embed:
            self._last_embed_ts = timestamp
        return await self._run(self._processor.process, data, timestamp, embed=embed)


async def serve(ws: WebSocket, handler: Callable[[WebSocket, Runtime], Awaitable[None]]) -> None:
    """Run a WebSocket handler: check the origin, report known errors, close."""
    runtime: Runtime = ws.app.state.runtime
    if not origin_allowed(ws, runtime.settings.cors_origins):
        await ws.close(CLOSE_REFUSED)
        return
    await ws.accept()
    # The client may disconnect at any time, also while the last message is being sent.
    with suppress(WebSocketDisconnect):
        try:
            await handler(ws, runtime)
            await ws.close(CLOSE_OK)
        except KNOWN_ERRORS as error:
            await ws.send_json({"type": "error", **to_client_error(error).body()})
            await ws.close(CLOSE_REFUSED)
