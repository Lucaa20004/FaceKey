"""Random challenge generation: which actions, in which order, with which timing.

A challenge is ``challenge_length`` (default 3) DISTINCT actions from the user's
enabled set, in random order: with all 6 enabled that is 6·5·4 = 120 sequences. Each
step gets a random delay before its prompt, so a pre-recorded video cannot be timed.

All randomness comes from :mod:`secrets` (the operating system's cryptographic
random generator), never from :mod:`random`, so challenges cannot be predicted.
The SERVER creates challenges; the client never chooses or modifies them.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

from facekey.config import Settings
from facekey.core.actions import ACTIONS, ActionId

#: Cryptographically secure random source used by default.
SECURE_RNG = secrets.SystemRandom()


class RandomSource(Protocol):
    """The two random operations a challenge needs (``secrets.SystemRandom`` has both)."""

    def sample(self, population: list, k: int) -> list:
        """Pick ``k`` distinct items in random order."""
        ...

    def uniform(self, a: float, b: float) -> float:
        """Random float in [a, b]."""
        ...


class NotEnoughActionsError(ValueError):
    """The user has fewer enabled actions than a challenge needs (use the PIN fallback)."""


@dataclass(frozen=True)
class ChallengeStep:
    """One step of a challenge."""

    action: ActionId
    prompt_delay_s: float
    """Random wait (face neutral) before the prompt is shown."""
    window_s: float | None
    """Time allowed after the prompt to reach the action's threshold.

    ``None`` = no per-step limit (currently the default, see
    ``Settings.challenge_step_window_s``); the challenge expiry still applies.
    """

    def is_late(self, seconds_since_prompt: float) -> bool:
        """True if the step's window (when there is one) has run out."""
        return self.window_s is not None and seconds_since_prompt > self.window_s

    @property
    def instruction(self) -> str:
        """Text to show the user for this step."""
        return ACTIONS[self.action].instruction


@dataclass(frozen=True)
class Challenge:
    """A server-issued, single-use challenge."""

    nonce: str
    """Random single-use id; binds results to this exact challenge (anti-replay)."""
    steps: tuple[ChallengeStep, ...]
    created_at: float
    """Monotonic server time (seconds) when the challenge was issued."""
    expires_at: float
    """Monotonic server time after which the challenge is no longer valid."""

    @property
    def actions(self) -> tuple[ActionId, ...]:
        """The action sequence, in order."""
        return tuple(step.action for step in self.steps)

    def is_expired(self, now: float) -> bool:
        """True once ``now`` is past the expiry time."""
        return now > self.expires_at


def number_of_sequences(n_enabled: int, length: int) -> int:
    """How many different challenges exist (ordered, no repeats), e.g. 6, 3 → 120."""
    return math.perm(n_enabled, length) if 0 <= length <= n_enabled else 0


def new_nonce(n_bytes: int) -> str:
    """A fresh URL-safe random nonce with ``n_bytes`` of randomness."""
    return secrets.token_urlsafe(n_bytes)


def generate_challenge(
    enabled_actions: Collection[ActionId | str],
    settings: Settings,
    now: float,
    rng: RandomSource = SECURE_RNG,
) -> Challenge:
    """Create a new random challenge from the user's enabled actions.

    Args:
        enabled_actions: Actions the user can perform (chosen at enrollment).
        settings: Length, timing and nonce size come from here.
        now: Current monotonic server time in seconds.
        rng: Random source; keep the secure default outside tests.

    Raises:
        NotEnoughActionsError: fewer distinct enabled actions than ``challenge_length``.
    """
    enabled = sorted({ActionId(a) for a in enabled_actions})
    if len(enabled) < settings.challenge_length:
        raise NotEnoughActionsError(
            f"{len(enabled)} enabled actions, a challenge needs {settings.challenge_length}"
        )
    actions = rng.sample(enabled, settings.challenge_length)
    steps = tuple(
        ChallengeStep(
            action=action,
            prompt_delay_s=rng.uniform(
                settings.challenge_prompt_delay_min_s, settings.challenge_prompt_delay_max_s
            ),
            window_s=settings.challenge_step_window_s,
        )
        for action in actions
    )
    return Challenge(
        nonce=new_nonce(settings.challenge_nonce_bytes),
        steps=steps,
        created_at=now,
        expires_at=now + settings.challenge_expiry_s,
    )
