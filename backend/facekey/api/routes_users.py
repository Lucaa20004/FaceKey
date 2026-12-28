"""REST endpoints: accounts, available actions and the PIN fallback."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request, Response
from pydantic import BaseModel, Field

from facekey.api.errors import InvalidInputError
from facekey.config import Settings
from facekey.core.actions import ACTIONS, ActionId
from facekey.storage.models import User
from facekey.storage.repository import Repository, WrongPinError, enabled_actions

router = APIRouter(prefix="/api")


def get_repository(request: Request) -> Repository:
    """The server's database."""
    return request.app.state.runtime.repository


def get_app_settings(request: Request) -> Settings:
    """The server's settings."""
    return request.app.state.runtime.settings


Repo = Annotated[Repository, Depends(get_repository)]
AppSettings = Annotated[Settings, Depends(get_app_settings)]


class ActionInfo(BaseModel):
    """A facial action the user can choose."""

    id: ActionId
    instruction: str


class CreateUserRequest(BaseModel):
    """Body of ``POST /api/users``."""

    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,32}$")
    pin: str = Field(pattern=r"^[0-9]+$", max_length=12)
    enabled_actions: list[ActionId] = list(ActionId)
    """May be shorter than a challenge (or empty): then only the PIN can be used."""


class UserInfo(BaseModel):
    """What the client may know about an account."""

    username: str
    enabled_actions: list[ActionId]
    enrolled: bool
    """True if a face is stored."""
    can_use_face: bool
    """False if too few actions are enabled for a challenge (PIN only)."""


class PinRequest(BaseModel):
    """Body of ``POST /api/auth/pin``."""

    username: str = Field(max_length=64)
    pin: str = Field(max_length=64)
    transfer_id: str | None = Field(None, max_length=64)
    """The demo transfer that a correct PIN should approve."""


class PinResponse(BaseModel):
    """Answer to a correct PIN (a wrong one is an error response)."""

    accepted: bool
    approval: str | None = None
    """Only if a ``transfer_id`` was sent; needed to confirm that transfer."""


class PublicConfig(BaseModel):
    """Settings the web page needs. Security thresholds are never included."""

    pin_min_length: int
    challenge_length: int
    debug: bool


def user_info(user: User, enrolled: bool, settings: Settings) -> UserInfo:
    """Public view of an account."""
    actions = enabled_actions(user)
    return UserInfo(
        username=user.username,
        enabled_actions=actions,
        enrolled=enrolled,
        can_use_face=len(actions) >= settings.challenge_length,
    )


@router.get("/config")
def public_config(settings: AppSettings) -> PublicConfig:
    """What the web page has to know about the server's configuration."""
    return PublicConfig(
        pin_min_length=settings.pin_min_length,
        challenge_length=settings.challenge_length,
        debug=settings.debug,
    )


@router.get("/actions")
def list_actions() -> list[ActionInfo]:
    """All facial actions, so users can deselect the ones they cannot perform."""
    return [ActionInfo(id=a.id, instruction=a.instruction) for a in ACTIONS.values()]


@router.post("/users", status_code=201)
def create_user(body: CreateUserRequest, repo: Repo, settings: AppSettings) -> UserInfo:
    """Create an account. The face is added afterwards through ``/ws/enroll``."""
    if len(body.pin) < settings.pin_min_length:
        raise InvalidInputError("pin", f"The PIN needs at least {settings.pin_min_length} digits")
    user = repo.create_user(body.username, body.pin, body.enabled_actions)
    return user_info(user, False, settings)


@router.get("/users/{username}")
def get_user(username: str, repo: Repo, settings: AppSettings) -> UserInfo:
    """The user's enabled actions and whether they have enrolled."""
    user = repo.get_user(username)
    return user_info(user, repo.is_enrolled(user.id), settings)


@router.delete("/users/{username}", status_code=204)
def delete_user(
    username: str,
    request: Request,
    repo: Repo,
    pin: Annotated[str | None, Header(alias="X-FaceKey-PIN", max_length=64)] = None,
) -> Response:
    """Delete the account and all its data. Needs the PIN in ``X-FaceKey-PIN``."""
    if pin is None:
        raise WrongPinError
    user_id = repo.check_pin(username, pin).id
    repo.delete_user(user_id)
    request.app.state.runtime.approvals.revoke_all(user_id)
    request.app.state.runtime.transfers.forget_user(user_id)
    return Response(status_code=204)


@router.post("/auth/pin", response_model_exclude_none=True)
def authenticate_with_pin(body: PinRequest, request: Request, repo: Repo) -> PinResponse:
    """Fallback for users who cannot or do not want to use their face."""
    user = repo.check_pin(body.username, body.pin)
    if body.transfer_id is None:
        return PinResponse(accepted=True)
    approval = request.app.state.runtime.approvals.issue(user.id, body.transfer_id)
    return PinResponse(accepted=True, approval=approval)
