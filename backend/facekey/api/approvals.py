"""Proof, checked by the server, that a user has just authenticated for ONE purpose.

A successful face or PIN check issues an approval: a random token bound to the user and
to what they approved (for example one bank transfer). It can be used once and only for
a short time. A protected action asks for the approval instead of believing a browser
that says "accepted".
"""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass


class NotApprovedError(PermissionError):
    """The approval is unknown, expired, already used or for something else."""


@dataclass(frozen=True)
class _Approval:
    """What an issued token stands for."""

    user_id: str
    purpose: str
    expires_at: float


class ApprovalStore:
    """Issued approvals, in memory only: a server restart cancels all of them."""

    def __init__(self, ttl_s: float, clock: Callable[[], float]) -> None:
        """Start empty; approvals are valid for ``ttl_s`` seconds of ``clock``."""
        self._ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._approvals: dict[str, _Approval] = {}

    def issue(self, user_id: str, purpose: str) -> str:
        """Create a token after a successful authentication."""
        now = self._clock()
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._approvals = {t: a for t, a in self._approvals.items() if a.expires_at > now}
            self._approvals[token] = _Approval(user_id, purpose, now + self._ttl_s)
        return token

    def consume(self, token: str, user_id: str, purpose: str) -> None:
        """Use up a token; raises :class:`NotApprovedError` unless it fits exactly.

        The token is gone afterwards in any case, so it cannot be tried on several things.
        """
        with self._lock:
            approval = self._approvals.pop(token, None)
        if (
            approval is None
            or approval.expires_at <= self._clock()
            or (approval.user_id, approval.purpose) != (user_id, purpose)
        ):
            raise NotApprovedError

    def revoke_all(self, user_id: str) -> None:
        """Cancel a user's approvals (their account is being deleted)."""
        with self._lock:
            self._approvals = {t: a for t, a in self._approvals.items() if a.user_id != user_id}
