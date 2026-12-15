"""One place that turns internal errors into what a client may see (REST and WebSocket)."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from facekey.core.challenge import NotEnoughActionsError
from facekey.storage.crypto import DecryptionError, EncryptionKeyError
from facekey.storage.repository import (
    LockedError,
    UsernameTakenError,
    UserNotFoundError,
    WrongPinError,
)


class StreamError(Exception):
    """A problem on a WebSocket that is reported to the client before closing."""

    def __init__(self, code: str, message: str) -> None:
        """Set the machine-readable code and the text for the user."""
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ClientError:
    """What the client is told about an error."""

    status: int
    code: str
    message: str
    retry_after_s: float | None = None

    def body(self) -> dict:
        """JSON form, the same for REST and WebSocket."""
        body: dict = {"code": self.code, "message": self.message}
        if self.retry_after_s is not None:
            body["retry_after_s"] = round(self.retry_after_s, 1)
        return body


#: Errors with a fixed answer. Messages are written here on purpose: an exception's own
#: text may contain internal details.
_FIXED: dict[type[Exception], ClientError] = {
    UsernameTakenError: ClientError(409, "USERNAME_TAKEN", "This username is already in use"),
    UserNotFoundError: ClientError(404, "USER_NOT_FOUND", "There is no such user"),
    WrongPinError: ClientError(401, "WRONG_PIN", "Wrong username or PIN"),
    NotEnoughActionsError: ClientError(
        409, "NOT_ENOUGH_ACTIONS", "Not enough facial actions are enabled. Use your PIN instead"
    ),
    EncryptionKeyError: ClientError(
        503, "NO_ENCRYPTION_KEY", "The server has no valid FACEKEY_ENCRYPTION_KEY"
    ),
    DecryptionError: ClientError(
        500, "STORED_DATA_UNREADABLE", "Stored data cannot be read. Was the key changed?"
    ),
}

#: Every error type :func:`to_client_error` knows.
KNOWN_ERRORS: tuple[type[Exception], ...] = (*_FIXED, LockedError, StreamError)


def to_client_error(error: Exception) -> ClientError:
    """Translate one of :data:`KNOWN_ERRORS`."""
    if isinstance(error, LockedError):
        message = "Too many failed attempts. Try again later"
        return ClientError(429, "LOCKED", message, retry_after_s=error.retry_after_s)
    if isinstance(error, StreamError):
        return ClientError(400, error.code, error.message)
    return next(answer for kind, answer in _FIXED.items() if isinstance(error, kind))


def install_error_handlers(app: FastAPI) -> None:
    """Answer known errors raised by REST endpoints with their JSON form."""

    async def handle(_request: Request, error: Exception) -> JSONResponse:
        """Build the response for one error."""
        answer = to_client_error(error)
        headers = {}
        if answer.retry_after_s is not None:
            headers["Retry-After"] = str(int(answer.retry_after_s) + 1)
        return JSONResponse(answer.body(), status_code=answer.status, headers=headers)

    for kind in KNOWN_ERRORS:
        app.add_exception_handler(kind, handle)
