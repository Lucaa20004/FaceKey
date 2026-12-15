"""Database tables. There is deliberately no column that could hold an image.

Columns named ``encrypted_*`` contain Fernet tokens (see ``crypto.py``). All times are
Unix timestamps in seconds.
"""

from __future__ import annotations

from enum import StrEnum
from uuid import uuid4

from sqlmodel import Field, SQLModel


class AuthMethod(StrEnum):
    """How a user tried to authenticate."""

    FACE = "FACE"
    PIN = "PIN"


def new_user_id() -> str:
    """Random user id, so a re-created username never matches old data."""
    return uuid4().hex


class User(SQLModel, table=True):
    """An account: name, PIN hash, chosen actions and lockout state."""

    id: str = Field(default_factory=new_user_id, primary_key=True)
    username: str = Field(unique=True, index=True)
    """Lowercase, so names differing only in case are the same user."""
    encrypted_pin_hash: bytes
    """A short PIN is easy to guess from its hash alone, so the hash is encrypted too."""
    enabled_actions: str
    """Comma-separated action ids the user can perform."""
    created_at: float
    face_failures: int = 0
    """Failed face attempts in a row."""
    face_locked_until: float = 0.0
    pin_failures: int = 0
    """Wrong PINs in a row."""
    pin_locked_until: float = 0.0


class IdentityTemplate(SQLModel, table=True):
    """A user's face template and resting blendshape levels, encrypted."""

    user_id: str = Field(foreign_key="user.id", primary_key=True)
    encrypted_data: bytes
    created_at: float


class ActionProfile(SQLModel, table=True):
    """A user's calibration and expression signature for one action, encrypted."""

    user_id: str = Field(foreign_key="user.id", primary_key=True)
    action: str = Field(primary_key=True)
    encrypted_data: bytes


class AuthAttempt(SQLModel, table=True):
    """Log of one authentication attempt: scores, timings and result only."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: str = Field(foreign_key="user.id", index=True)
    created_at: float
    method: str
    accepted: bool
    reason: str | None = None
    """Why it was denied."""
    duration_s: float | None = None
    identity_score: float | None = None
    signature_score: float | None = None
    fused_score: float | None = None
    steps: str = "[]"
    """JSON list with action, reaction time, peak and signature score of every step."""
