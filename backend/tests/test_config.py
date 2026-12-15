"""Tests for settings loading and validation."""

import pytest
from pydantic import ValidationError

from facekey.config import Settings


def test_defaults_match_spec() -> None:
    """Defaults equal the values in docs/SPEC.md."""
    s = Settings()
    assert s.host == "127.0.0.1"
    assert s.challenge_length == 3
    assert s.challenge_step_window_s is None  # per-step limit temporarily disabled
    assert s.challenge_min_reaction_s == 0.15
    assert s.identity_check_every_n_frames == 5
    assert s.enrollment_reps_per_action == 5
    assert (s.fusion_weight_identity, s.fusion_weight_signature) == (0.6, 0.4)
    assert s.encryption_key is None


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """FACEKEY_* variables override defaults; the key stays secret in repr."""
    monkeypatch.setenv("FACEKEY_CHALLENGE_STEP_WINDOW_S", "2.0")
    monkeypatch.setenv("FACEKEY_ENCRYPTION_KEY", "secret")
    s = Settings()
    assert s.challenge_step_window_s == 2.0
    assert s.encryption_key is not None
    assert s.encryption_key.get_secret_value() == "secret"
    assert "secret" not in repr(s)


def test_empty_env_value_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty variable (as in .env.example) falls back to the default."""
    monkeypatch.setenv("FACEKEY_ENCRYPTION_KEY", "")
    assert Settings().encryption_key is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"fusion_weight_identity": 0.7, "fusion_weight_signature": 0.4},
        {"challenge_prompt_delay_min_s": 2.0, "challenge_prompt_delay_max_s": 1.0},
        {"challenge_min_reaction_s": 2.0, "challenge_step_window_s": 1.5},
        {"challenge_length": 7},
        {"identity_threshold": 1.5},
        {"identity_threshold": 0.7, "identity_full_similarity": 0.7},
        {"signature_threshold_min": 0.3, "signature_threshold_max": 0.2},
        {"activation_threshold_min": 0.2, "neutral_max_activation": 0.2},
    ],
)
def test_invalid_settings_rejected(overrides: dict) -> None:
    """Out-of-range or contradictory settings are rejected."""
    with pytest.raises(ValidationError):
        Settings(**overrides)


def test_step_window_can_be_re_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The disabled per-step window comes back by setting the variable."""
    monkeypatch.setenv("FACEKEY_CHALLENGE_STEP_WINDOW_S", "2.5")
    assert Settings().challenge_step_window_s == 2.5
    monkeypatch.setenv("FACEKEY_CHALLENGE_STEP_WINDOW_S", "")
    assert Settings().challenge_step_window_s is None
