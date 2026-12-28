"""One place that turns internal errors into what a client may see (REST and WebSocket)."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from facekey.api.approvals import NotApprovedError
from facekey.api.transfers import TransferNotFoundError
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


class InvalidInputError(ValueError):
    """A value sent by the client is not acceptable."""

    def __init__(self, field: str, message: str) -> None:
        """Name the input field and explain what is expected."""
        super().__init__(message)
        self.field = field
        self.message = message


#: What is expected in the fields a person fills in.
_FIELD_HELP = {
    "username": "Usernames have 3 to 32 letters, digits, dots, dashes or underscores",
    "pin": "The PIN may only contain digits, at most 12",
    "recipient": "Enter a recipient (at most 64 characters)",
    "amount_cents": "Enter an amount between 0.01 and 1,000,000.00",
}


@dataclass(frozen=True)
class ClientError:
    """What the client is told about an error."""

    status: int
    code: str
    message: str
    retry_after_s: float | None = None
    field: str | None = None
    """Name of the invalid input field."""

    def body(self) -> dict:
        """JSON form, the same for REST and WebSocket."""
        body: dict = {"code": self.code, "message": self.message}
        if self.retry_after_s is not None:
            body["retry_after_s"] = round(self.retry_after_s, 1)
        if self.field is not None:
            body["field"] = self.field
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
    NotApprovedError: ClientError(
        403, "NOT_APPROVED", "This action was not approved. Verify yourself again"
    ),
    TransferNotFoundError: ClientError(
        404, "TRANSFER_NOT_FOUND", "This transfer is no longer available. Start again"
    ),
    EncryptionKeyError: ClientError(
        503, "NO_ENCRYPTION_KEY", "The server has no valid FACEKEY_ENCRYPTION_KEY"
    ),
    DecryptionError: ClientError(
        500, "STORED_DATA_UNREADABLE", "Stored data cannot be read. Was the key changed?"
    ),
}

#: Every error type :func:`to_client_error` knows.
KNOWN_ERRORS: tuple[type[Exception], ...] = (
    *_FIXED,
    LockedError,
    StreamError,
    InvalidInputError,
)


def to_client_error(error: Exception) -> ClientError:
    """Translate one of :data:`KNOWN_ERRORS`."""
    if isinstance(error, LockedError):
        message = "Too many failed attempts. Try again later"
        return ClientError(429, "LOCKED", message, retry_after_s=error.retry_after_s)
    if isinstance(error, StreamError):
        return ClientError(400, error.code, error.message)
    if isinstance(error, InvalidInputError):
        return ClientError(422, "INVALID_INPUT", error.message, field=error.field)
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

    async def handle_invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        """Name the first invalid field. FastAPI's own answer would repeat the PIN."""
        parts = [str(p) for p in error.errors()[0]["loc"][1:]]
        field = parts[0] if parts else "body"
        message = _FIELD_HELP.get(field, "The request is not valid")
        return await handle(request, InvalidInputError(field, message))

    app.add_exception_handler(RequestValidationError, handle_invalid)
    for kind in KNOWN_ERRORS:
        app.add_exception_handler(kind, handle)
