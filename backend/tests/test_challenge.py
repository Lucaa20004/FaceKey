"""Tests for secure random challenge generation."""

import secrets
from collections import Counter
from pathlib import Path

import pytest

from facekey.config import Settings
from facekey.core import challenge as challenge_module
from facekey.core.actions import ActionId
from facekey.core.challenge import (
    SECURE_RNG,
    Challenge,
    ChallengeStep,
    NotEnoughActionsError,
    generate_challenge,
    number_of_sequences,
)

SETTINGS = Settings()
ALL = list(ActionId)


def test_number_of_sequences() -> None:
    """3 of 6 actions in order gives 6·5·4 = 120 sequences."""
    assert number_of_sequences(6, 3) == 120
    assert number_of_sequences(4, 3) == 24
    assert number_of_sequences(2, 3) == 0


def test_challenge_has_distinct_enabled_actions() -> None:
    """Steps use only enabled actions, without repeats, in the configured length."""
    enabled = [ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH, ActionId.CLOSE_EYES]
    for _ in range(50):
        c = generate_challenge(enabled, SETTINGS, now=10.0)
        assert len(c.steps) == SETTINGS.challenge_length
        assert len(set(c.actions)) == len(c.actions)
        assert set(c.actions) <= set(enabled)


def test_challenge_timing_comes_from_settings() -> None:
    """Expiry, windows and random delays follow the settings."""
    c = generate_challenge(ALL, SETTINGS, now=10.0)
    assert c.created_at == 10.0
    assert c.expires_at == 10.0 + SETTINGS.challenge_expiry_s
    for step in c.steps:
        assert step.window_s == SETTINGS.challenge_step_window_s
        assert (
            SETTINGS.challenge_prompt_delay_min_s
            <= step.prompt_delay_s
            <= SETTINGS.challenge_prompt_delay_max_s
        )


def test_expiry() -> None:
    """A challenge is valid until expires_at and expired after."""
    c = generate_challenge(ALL, SETTINGS, now=0.0)
    assert not c.is_expired(SETTINGS.challenge_expiry_s)
    assert c.is_expired(SETTINGS.challenge_expiry_s + 0.001)


def test_nonce_is_long_and_unique() -> None:
    """Every challenge gets a different nonce with the configured randomness."""
    nonces = {generate_challenge(ALL, SETTINGS, now=0.0).nonce for _ in range(500)}
    assert len(nonces) == 500
    # token_urlsafe: ~1.3 characters per byte of randomness
    assert all(len(n) >= SETTINGS.challenge_nonce_bytes for n in nonces)


def test_all_120_sequences_are_reachable() -> None:
    """With all 6 actions, every one of the 120 orderings shows up (no hidden bias)."""
    counts = Counter(generate_challenge(ALL, SETTINGS, now=0.0).actions for _ in range(4000))
    assert len(counts) == 120
    # Each sequence expected ~33 times; a heavily biased generator would fail this.
    assert min(counts.values()) > 5


def test_not_enough_actions() -> None:
    """Fewer enabled actions than the challenge length is an error (use PIN fallback)."""
    with pytest.raises(NotEnoughActionsError):
        generate_challenge([ActionId.SMILE, ActionId.FROWN], SETTINGS, now=0.0)
    # Duplicates do not count twice.
    with pytest.raises(NotEnoughActionsError):
        generate_challenge(["SMILE", "SMILE", "FROWN"], SETTINGS, now=0.0)


def test_accepts_action_names_and_rejects_unknown() -> None:
    """Action names as strings work; unknown names are rejected."""
    c = generate_challenge(["SMILE", "FROWN", "OPEN_MOUTH"], SETTINGS, now=0.0)
    assert set(c.actions) == {ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH}
    with pytest.raises(ValueError):
        generate_challenge(["SMILE", "FROWN", "WINK"], SETTINGS, now=0.0)


def test_uses_cryptographic_randomness() -> None:
    """The default random source is the OS's secure generator, not `random`."""
    assert isinstance(SECURE_RNG, secrets.SystemRandom)
    source = Path(challenge_module.__file__).read_text(encoding="utf-8")
    assert "import random" not in source


def test_injected_rng_is_used() -> None:
    """A custom random source decides the order and delays (used by tests/tools)."""

    class Fixed:
        """Deterministic stand-in for SystemRandom."""

        def sample(self, population: list, k: int) -> list:
            """Always the first k, reversed."""
            return list(reversed(population[:k]))

        def uniform(self, a: float, b: float) -> float:
            """Always the upper bound."""
            return b

    c = generate_challenge(ALL, SETTINGS, now=0.0, rng=Fixed())
    first_three = sorted(ALL)[:3]
    assert c.actions == tuple(reversed(first_three))
    assert all(s.prompt_delay_s == SETTINGS.challenge_prompt_delay_max_s for s in c.steps)


def test_step_instruction_text() -> None:
    """Each step exposes the text to show the user."""
    step = ChallengeStep(ActionId.RAISE_EYEBROWS, prompt_delay_s=0.5, window_s=1.5)
    assert step.instruction == "Raise your eyebrows"
    c = Challenge("n", (step,), created_at=0.0, expires_at=1.0)
    assert c.actions == (ActionId.RAISE_EYEBROWS,)


def test_step_window_none_means_no_limit() -> None:
    """Without a window a step is never late; with one, it is after the window."""
    open_ended = ChallengeStep(ActionId.SMILE, prompt_delay_s=0.5, window_s=None)
    assert not open_ended.is_late(1000.0)
    limited = ChallengeStep(ActionId.SMILE, prompt_delay_s=0.5, window_s=1.5)
    assert not limited.is_late(1.5)
    assert limited.is_late(1.51)
