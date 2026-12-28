"""Pending transfers of the fictional demo bank (in memory, no real money)."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass


class TransferNotFoundError(LookupError):
    """There is no such pending transfer (unknown, expired, replaced or already done)."""


@dataclass(frozen=True)
class Transfer:
    """One transfer. It never changes: what the user approves is what is executed."""

    id: str
    user_id: str
    username: str
    recipient: str
    amount_cents: int
    expires_at: float


class TransferStore:
    """At most one pending transfer per user; a new one replaces the old one."""

    def __init__(self, ttl_s: float, clock: Callable[[], float]) -> None:
        """Start empty; transfers must be confirmed within ``ttl_s`` seconds."""
        self._ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._by_user: dict[str, Transfer] = {}

    def create(self, user_id: str, username: str, recipient: str, amount_cents: int) -> Transfer:
        """Prepare a transfer that still has to be approved."""
        transfer = Transfer(
            id=secrets.token_urlsafe(16),
            user_id=user_id,
            username=username,
            recipient=recipient,
            amount_cents=amount_cents,
            expires_at=self._clock() + self._ttl_s,
        )
        with self._lock:
            self._by_user[user_id] = transfer
        return transfer

    def get(self, transfer_id: str) -> Transfer:
        """Find a pending transfer; raises :class:`TransferNotFoundError`."""
        with self._lock:
            found = next((t for t in self._by_user.values() if t.id == transfer_id), None)
        if found is None or found.expires_at <= self._clock():
            raise TransferNotFoundError
        return found

    def finish(self, transfer: Transfer) -> None:
        """Remove a transfer that has been executed."""
        with self._lock:
            if self._by_user.get(transfer.user_id) == transfer:
                del self._by_user[transfer.user_id]

    def forget_user(self, user_id: str) -> None:
        """Remove a user's transfer (their account is being deleted)."""
        with self._lock:
            self._by_user.pop(user_id, None)
