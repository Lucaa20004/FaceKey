"""Suggests score ranges and conflict lists from the calibrations of the tuning group.

It only writes a suggestion. Look at it, change ``SCORE_RANGES`` by hand and run the tests.

Usage (from ``backend/``)::

    uv run python scripts/tune.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.api.errors import StreamError  # noqa: E402
from facekey.api.frames import CameraFrameProcessor, SharedEmbedder  # noqa: E402
from facekey.config import get_settings  # noqa: E402
from research.dataset import Dataset, Kind  # noqa: E402
from research.replay import load_features  # noqa: E402
from research.tuning import sample, tuning_report  # noqa: E402


def main() -> int:
    """Analyze all calibrations and write the suggestion."""
    settings = get_settings()
    dataset = Dataset(settings.research_data_dir)
    embedder = SharedEmbedder(settings)
    samples = []
    for session in dataset.sessions():
        if session.kind is not Kind.CALIBRATION:
            continue
        try:
            features = load_features(
                dataset, session, lambda: CameraFrameProcessor(settings, embedder), settings
            )
            samples.append(sample(session, features))
        except StreamError as error:
            raise SystemExit(f"Not possible: {error}") from None
        except ValueError as error:
            print(f"Skipped: {error}")
    if not samples:
        raise SystemExit("No usable calibrations yet (record_session.py session T01 --tuning).")
    text = tuning_report(samples, settings)
    path = dataset.root / "reports" / f"tuning-{datetime.now():%Y%m%d-%H%M%S}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved as {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
