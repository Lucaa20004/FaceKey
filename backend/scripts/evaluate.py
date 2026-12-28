"""Evaluates the research recordings and writes a report with tables and charts.

Every recording goes through the product's own face analysis, verifier and decision, with
the CURRENT settings. The analysis of the images is cached next to each recording, so
trying other thresholds afterwards takes seconds.

Usage (from ``backend/``)::

    uv run python scripts/evaluate.py                     # everything
    uv run python scripts/evaluate.py --exclude P01 P02   # without the tuning group
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.api.errors import StreamError  # noqa: E402
from facekey.api.frames import CameraFrameProcessor, SharedEmbedder  # noqa: E402
from facekey.config import get_settings  # noqa: E402
from research.analysis import evaluate  # noqa: E402
from research.dataset import Dataset  # noqa: E402
from research.report import warnings, write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Evaluate the dataset and print where the report is."""
    parser = argparse.ArgumentParser(description="FaceKey evaluation")
    parser.add_argument(
        "--exclude", nargs="+", default=[], metavar="CODE", help="participants to leave out"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset = Dataset(settings.research_data_dir)
    if unknown := set(args.exclude) - set(dataset.participants()):
        raise SystemExit(f"Unknown participants: {', '.join(sorted(unknown))}")
    embedder = SharedEmbedder(settings)
    try:
        result = evaluate(
            dataset,
            lambda: CameraFrameProcessor(settings, embedder),
            settings,
            exclude=args.exclude,
            progress=print,
        )
    except StreamError as error:
        raise SystemExit(f"Not possible: {error}") from None
    if not result.attempts:
        if result.skipped:
            raise SystemExit(
                f"{len(result.skipped)} recordings found, but the claimed people have no usable "
                f"enrollment (enrollments: {result.enrollments or 'none'})."
            )
        raise SystemExit("There are no authentication recordings to evaluate yet.")
    folder = dataset.root / "reports" / f"{datetime.now():%Y%m%d-%H%M%S}"
    path = write_report(result, folder)
    for note in warnings(result):
        print("NOTE:", note)
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
