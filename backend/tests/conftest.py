"""Shared pytest fixtures."""

import os

import pytest

from facekey.config import Settings


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore the developer's .env and FACEKEY_* variables so tests see only defaults."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in list(os.environ):
        if name.startswith("FACEKEY_"):
            monkeypatch.delenv(name)
