"""Download the model files FaceKey needs into ``backend/models/`` (gitignored).

* MediaPipe Face Landmarker (``face_landmarker.task``) is downloaded directly.
* InsightFace ``buffalo_l`` downloads itself on first use. Pass ``--insightface`` to
  trigger that download now (requires the ``insightface`` package, added in Phase 2).

Usage (from ``backend/``)::

    uv run python scripts/download_models.py [--force] [--insightface]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.config import get_settings  # noqa: E402

#: Sanity check: a real face_landmarker.task is a few MB; anything tiny is an error page.
MIN_MODEL_BYTES = 100_000


def download_file(url: str, dest: Path, *, force: bool = False) -> bool:
    """Download ``url`` to ``dest`` atomically.

    Returns ``True`` if a download happened, ``False`` if ``dest`` already existed.
    Raises ``RuntimeError`` if the downloaded file is suspiciously small.
    """
    if dest.is_file() and not force:
        return False
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS model URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (https checked)
                shutil.copyfileobj(response, tmp)
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise

    size = tmp_path.stat().st_size
    if size < MIN_MODEL_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded file from {url} is only {size} bytes")
    tmp_path.replace(dest)
    return True


def download_insightface(model_name: str, models_dir: Path) -> None:
    """Download (only, without loading) InsightFace's model pack into ``models_dir``."""
    try:
        from insightface.utils.storage import ensure_available
    except ImportError:
        print(f"  insightface is not installed; '{model_name}' will download itself on first use.")
        return
    path = ensure_available("models", model_name, root=str(models_dir))
    # InsightFace keeps the ~290 MB zip after unpacking; it is never needed again.
    (models_dir / "models" / f"{model_name}.zip").unlink(missing_ok=True)
    print(f"  InsightFace '{model_name}' ready in {path}")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and download the models."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument(
        "--insightface", action="store_true", help="also fetch InsightFace buffalo_l now"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    dest = settings.face_landmarker_path
    print(f"MediaPipe Face Landmarker -> {dest}")
    if download_file(settings.face_landmarker_url, dest, force=args.force):
        print(f"  downloaded ({dest.stat().st_size / 1e6:.1f} MB)")
    else:
        print("  already present (use --force to re-download)")

    if args.insightface:
        print(f"InsightFace {settings.insightface_model_name} -> {settings.models_dir}")
        download_insightface(settings.insightface_model_name, settings.models_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
