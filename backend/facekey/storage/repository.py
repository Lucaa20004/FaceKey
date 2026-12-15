"""All database access: accounts, encrypted templates, attempt log and lockout.

Lockout: after ``max_failed_attempts`` failures in a row a method is locked for
``lockout_duration_s``. Face and PIN are counted separately, so a locked face login
still leaves the PIN fallback, and the PIN cannot be guessed without limit either. The
state is stored in the database and survives a restart.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sqlalchemy import Engine, event
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, create_engine, delete, select

from facekey.config import Settings
from facekey.core import signature
from facekey.core.actions import ActionId
from facekey.core.enrollment import EnrollmentResult
from facekey.storage.crypto import TemplateCipher, hash_pin, pin_matches
from facekey.storage.models import ActionProfile, AuthAttempt, AuthMethod, IdentityTemplate, User


class UsernameTakenError(ValueError):
    """An account with this name already exists."""


class UserNotFoundError(LookupError):
    """There is no such account (or it was deleted meanwhile)."""


class WrongPinError(ValueError):
    """Wrong PIN or unknown username (deliberately not distinguished)."""


class LockedError(RuntimeError):
    """Too many failures; try again after ``retry_after_s``."""

    def __init__(self, retry_after_s: float) -> None:
        """Remember how long the lock still lasts."""
        super().__init__(f"locked for {retry_after_s:.0f}s")
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class StoredEnrollment:
    """A user's decrypted templates, as the core logic needs them."""

    identity_template: np.ndarray
    neutral_baseline: Mapping[str, float]
    profiles: Mapping[ActionId, signature.ActionProfile]


def _on_connect(connection: Any, _record: Any) -> None:
    """SQLite options: enforce foreign keys and overwrite deleted data with zeros."""
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.execute("PRAGMA secure_delete = ON")
    cursor.close()


def open_database(url: str) -> Engine:
    """Connect to SQLite and create missing tables."""
    engine = create_engine(url, connect_args={"check_same_thread": False})
    event.listen(engine, "connect", _on_connect)
    SQLModel.metadata.create_all(engine)
    return engine


def _profile_to_json(profile: signature.ActionProfile) -> dict[str, Any]:
    """Plain-data form of a core action profile."""
    return asdict(profile)


def _profile_from_json(data: dict[str, Any]) -> signature.ActionProfile:
    """Inverse of :func:`_profile_to_json`."""
    curves = tuple(
        signature.ActionCurve(**(c | {"values": tuple(c["values"])})) for c in data["curves"]
    )
    return signature.ActionProfile(
        **(data | {"action": ActionId(data["action"]), "curves": curves})
    )


def _join_actions(actions: Collection[ActionId]) -> str:
    """Store actions as text, without duplicates and in a fixed order."""
    return ",".join(a for a in ActionId if a in set(actions))


def enabled_actions(user: User) -> list[ActionId]:
    """The actions this user can perform."""
    return [ActionId(a) for a in user.enabled_actions.split(",") if a]


class Repository:
    """Reads and writes FaceKey's data. Safe to use from several threads."""

    def __init__(self, settings: Settings, clock: Callable[[], float] = time.time) -> None:
        """Open the database.

        Args:
            settings: Database URL, encryption key and lockout configuration.
            clock: Unix time source (replaced in tests).

        Raises:
            EncryptionKeyError: if no valid encryption key is configured.
        """
        self.settings = settings
        self._clock = clock
        self._cipher = TemplateCipher(settings.encryption_key)
        self._engine = open_database(settings.database_url)
        # Makes "check lock, verify, count failure" one step: parallel requests must
        # not get extra guesses.
        self._attempt_lock = threading.Lock()
        self._dummy_hash = hash_pin("", settings.pin_hash_log2_n)

    def close(self) -> None:
        """Close all database connections."""
        self._engine.dispose()

    def _session(self) -> Session:
        """A new session whose objects stay readable after it is closed."""
        return Session(self._engine, expire_on_commit=False)

    @staticmethod
    def _find(session: Session, username: str) -> User | None:
        """Look up a user by name, ignoring case."""
        return session.exec(select(User).where(User.username == username.lower())).first()

    @staticmethod
    def _get(session: Session, user_id: str) -> User:
        """Look up a user by id; raises :class:`UserNotFoundError`."""
        user = session.get(User, user_id)
        if user is None:
            raise UserNotFoundError(user_id)
        return user

    # -------------------------------------------------------------- accounts
    def create_user(self, username: str, pin: str, actions: Collection[ActionId]) -> User:
        """Create an account; raises :class:`UsernameTakenError` if the name is in use."""
        user = User(
            username=username.lower(),
            encrypted_pin_hash=b"",
            enabled_actions=_join_actions(actions),
            created_at=self._clock(),
        )
        hashed = hash_pin(pin, self.settings.pin_hash_log2_n)
        user.encrypted_pin_hash = self._cipher.encrypt(hashed, f"{user.id}:pin")
        with self._session() as session:
            session.add(user)
            try:
                session.commit()
            except IntegrityError:
                raise UsernameTakenError(username) from None
        return user

    def get_user(self, username: str) -> User:
        """Find an account by name; raises :class:`UserNotFoundError`."""
        with self._session() as session:
            user = self._find(session, username)
        if user is None:
            raise UserNotFoundError(username)
        return user

    def delete_user(self, user_id: str) -> None:
        """Delete the account and everything stored about it, including the log."""
        with self._session() as session:
            for table in (IdentityTemplate, ActionProfile, AuthAttempt):
                session.exec(delete(table).where(table.user_id == user_id))
            session.exec(delete(User).where(User.id == user_id))
            session.commit()

    # ------------------------------------------------------------- templates
    def save_enrollment(self, user_id: str, result: EnrollmentResult) -> None:
        """Encrypt and store an enrollment, replacing any earlier one completely."""
        identity = {
            "template": [float(v) for v in result.identity_template],
            "baseline": dict(result.neutral_baseline),
        }
        with self._session() as session:
            user = self._get(session, user_id)
            for table in (IdentityTemplate, ActionProfile):
                session.exec(delete(table).where(table.user_id == user_id))
            session.add(
                IdentityTemplate(
                    user_id=user_id,
                    encrypted_data=self._cipher.encrypt(identity, f"{user_id}:identity"),
                    created_at=self._clock(),
                )
            )
            for action, profile in result.profiles.items():
                token = self._cipher.encrypt(
                    _profile_to_json(profile), f"{user_id}:action:{action}"
                )
                session.add(
                    ActionProfile(user_id=user_id, action=action.value, encrypted_data=token)
                )
            user.enabled_actions = _join_actions(result.profiles)
            session.add(user)
            session.commit()

    def is_enrolled(self, user_id: str) -> bool:
        """True if the user has a stored face template."""
        with self._session() as session:
            return session.get(IdentityTemplate, user_id) is not None

    def load_enrollment(self, user_id: str) -> StoredEnrollment | None:
        """Decrypt a user's templates, or ``None`` if they never enrolled."""
        with self._session() as session:
            row = session.get(IdentityTemplate, user_id)
            if row is None:
                return None
            profiles = session.exec(
                select(ActionProfile).where(ActionProfile.user_id == user_id)
            ).all()
        identity = self._cipher.decrypt(row.encrypted_data, f"{user_id}:identity")
        return StoredEnrollment(
            identity_template=np.array(identity["template"], dtype=np.float32),
            neutral_baseline=identity["baseline"],
            profiles={
                ActionId(p.action): _profile_from_json(
                    self._cipher.decrypt(p.encrypted_data, f"{user_id}:action:{p.action}")
                )
                for p in profiles
            },
        )

    # -------------------------------------------------- attempts and lockout
    def check_pin(self, username: str, pin: str) -> User:
        """Verify a PIN, count and log the attempt, and return the user.

        A correct PIN also lifts a face lock: the user has proven who they are.

        Raises:
            WrongPinError: wrong PIN or unknown user.
            LockedError: too many wrong PINs; the PIN is not even checked.
        """
        with self._attempt_lock, self._session() as session:
            user = self._find(session, username)
            if user is None:
                pin_matches(pin, self._dummy_hash)  # same duration as for a real user
                raise WrongPinError
            remaining = user.pin_locked_until - self._clock()
            if remaining > 0:
                raise LockedError(remaining)
            hashed = self._cipher.decrypt(user.encrypted_pin_hash, f"{user.id}:pin")
            correct = pin_matches(pin, hashed)
            if correct:
                user.pin_failures, user.pin_locked_until = 0, 0.0
                user.face_failures, user.face_locked_until = 0, 0.0
            else:
                user.pin_failures, user.pin_locked_until = self._count_failure(user.pin_failures)
            session.add(user)
            session.add(
                AuthAttempt(
                    user_id=user.id,
                    created_at=self._clock(),
                    method=AuthMethod.PIN,
                    accepted=correct,
                    reason=None if correct else "WRONG_PIN",
                )
            )
            session.commit()
        if not correct:
            raise WrongPinError
        return user

    def require_face_unlocked(self, user_id: str) -> None:
        """Raise :class:`LockedError` while face authentication is locked."""
        with self._session() as session:
            remaining = self._get(session, user_id).face_locked_until - self._clock()
        if remaining > 0:
            raise LockedError(remaining)

    def record_face_attempt(
        self,
        user_id: str,
        *,
        accepted: bool,
        reason: str | None = None,
        duration_s: float | None = None,
        identity_score: float | None = None,
        signature_score: float | None = None,
        fused_score: float | None = None,
        steps: Collection[Mapping[str, Any]] = (),
    ) -> float:
        """Log a face attempt and update the lockout; return the lock time in seconds."""
        with self._attempt_lock, self._session() as session:
            user = self._get(session, user_id)
            if accepted:
                user.face_failures, user.face_locked_until = 0, 0.0
            else:
                user.face_failures, user.face_locked_until = self._count_failure(user.face_failures)
            session.add(user)
            session.add(
                AuthAttempt(
                    user_id=user_id,
                    created_at=self._clock(),
                    method=AuthMethod.FACE,
                    accepted=accepted,
                    reason=reason,
                    duration_s=duration_s,
                    identity_score=identity_score,
                    signature_score=signature_score,
                    fused_score=fused_score,
                    steps=json.dumps(list(steps)),
                )
            )
            session.commit()
            return max(0.0, user.face_locked_until - self._clock())

    def _count_failure(self, failures: int) -> tuple[int, float]:
        """New (failures in a row, locked until) after one more failure."""
        failures += 1
        if failures >= self.settings.max_failed_attempts:
            return 0, self._clock() + self.settings.lockout_duration_s
        return failures, 0.0

    def attempts(self, user_id: str) -> list[AuthAttempt]:
        """The user's attempt log, oldest first."""
        with self._session() as session:
            query = select(AuthAttempt).where(AuthAttempt.user_id == user_id)
            return list(session.exec(query.order_by(AuthAttempt.id)).all())
