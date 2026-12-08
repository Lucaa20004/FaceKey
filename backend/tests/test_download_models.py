"""Tests for the model download helper (no network access)."""

import importlib.util
import io
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_models.py"
_spec = importlib.util.spec_from_file_location("download_models", _SCRIPT)
assert _spec and _spec.loader
download_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download_models)


def _fake_urlopen(payload: bytes):
    """Build a fake urlopen that returns ``payload`` (no network)."""

    def _open(url: str, timeout: float):
        """Return the payload as a file-like object."""
        return io.BytesIO(payload)

    return _open


def test_skips_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing model is not downloaded again."""
    dest = tmp_path / "m.task"
    dest.write_bytes(b"old")
    monkeypatch.setattr(download_models.urllib.request, "urlopen", _fake_urlopen(b"x" * 200_000))
    assert download_models.download_file("https://example.test/m", dest) is False
    assert dest.read_bytes() == b"old"


def test_downloads_and_replaces_with_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--force downloads, creates folders and leaves no temp file."""
    dest = tmp_path / "sub" / "m.task"
    payload = b"x" * 200_000
    monkeypatch.setattr(download_models.urllib.request, "urlopen", _fake_urlopen(payload))
    assert download_models.download_file("https://example.test/m", dest, force=True) is True
    assert dest.read_bytes() == payload
    assert not list(dest.parent.glob("*.part"))


def test_rejects_tiny_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny download (e.g. an error page) is rejected and cleaned up."""
    dest = tmp_path / "m.task"
    monkeypatch.setattr(download_models.urllib.request, "urlopen", _fake_urlopen(b"<html>404"))
    with pytest.raises(RuntimeError):
        download_models.download_file("https://example.test/m", dest)
    assert not dest.exists()
    assert not list(tmp_path.glob("*.part"))


def test_rejects_non_https(tmp_path: Path) -> None:
    """Only HTTPS URLs are allowed."""
    with pytest.raises(ValueError):
        download_models.download_file("http://example.test/m", tmp_path / "m.task")


def test_insightface_download_removes_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After InsightFace unpacks its model pack, the leftover zip is deleted."""
    import insightface.utils.storage as storage

    def fake_ensure_available(sub_dir: str, name: str, root: str) -> str:
        """Pretend to download: create the unpacked folder and the leftover zip."""
        base = Path(root) / sub_dir
        (base / name).mkdir(parents=True)
        (base / f"{name}.zip").write_bytes(b"zip")
        return str(base / name)

    monkeypatch.setattr(storage, "ensure_available", fake_ensure_available)
    download_models.download_insightface("buffalo_l", tmp_path)
    assert (tmp_path / "models" / "buffalo_l").is_dir()
    assert not (tmp_path / "models" / "buffalo_l.zip").exists()
