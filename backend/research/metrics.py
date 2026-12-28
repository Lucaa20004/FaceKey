"""Error rates and other statistics. Plain functions, no knowledge of recordings."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

#: Standard normal quantile of a two-sided 95 % interval.
_Z95 = 1.959963984540054


@dataclass(frozen=True)
class Rate:
    """``k`` out of ``n``, with a 95 % Wilson interval."""

    k: int
    n: int

    @property
    def value(self) -> float | None:
        """The rate, or ``None`` without data."""
        return self.k / self.n if self.n else None

    @property
    def interval(self) -> tuple[float, float] | None:
        """95 % interval. Unlike k/n ± error it is also sensible for 0 out of n."""
        if not self.n:
            return None
        p, z2 = self.k / self.n, _Z95**2
        center = (p + z2 / (2 * self.n)) / (1 + z2 / self.n)
        half = (_Z95 / (1 + z2 / self.n)) * math.sqrt(p * (1 - p) / self.n + z2 / (4 * self.n**2))
        return max(0.0, center - half), min(1.0, center + half)

    def __str__(self) -> str:
        """Readable form with the interval and the counts."""
        if self.interval is None or self.value is None:
            return "no data"
        low, high = self.interval
        return f"{self.value:.1%} [{low:.1%}, {high:.1%}] ({self.k}/{self.n})"


def rate(outcomes: Iterable[bool]) -> Rate:
    """Share of true values."""
    values = list(outcomes)
    return Rate(sum(values), len(values))


def error_curves(
    genuine: Sequence[float], impostor: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, FAR, FRR) at every score, accepting scores >= threshold."""
    g, i = np.sort(genuine), np.sort(impostor)
    thresholds = np.append(np.unique(np.concatenate([g, i])), np.inf)
    far = 1 - np.searchsorted(i, thresholds, side="left") / len(i)
    frr = np.searchsorted(g, thresholds, side="left") / len(g)
    return thresholds, far, frr


def equal_error_rate(genuine: Sequence[float], impostor: Sequence[float]) -> float | None:
    """Error rate where FAR = FRR (interpolated), or ``None`` without data."""
    if not len(genuine) or not len(impostor):
        return None
    _, far, frr = error_curves(genuine, impostor)
    after = int(np.argmax(frr >= far))  # exists: the last threshold rejects everybody
    if after == 0 or frr[after] == far[after]:
        return float(max(far[after], frr[after]))
    before = after - 1
    gap_before, gap_after = far[before] - frr[before], frr[after] - far[after]
    share = gap_before / (gap_before + gap_after)
    return float(frr[before] + share * (frr[after] - frr[before]))


@dataclass(frozen=True)
class ActionScore:
    """Detection quality of one action."""

    n: int
    """How often it was requested."""
    precision: float | None
    recall: float | None
    f1: float | None


def action_scores(pairs: Sequence[tuple[str, str | None]]) -> Mapping[str, ActionScore]:
    """Per-action scores from (requested, detected or ``None``) pairs."""
    scores = {}
    for action in sorted({a for pair in pairs for a in pair if a is not None}):
        hits = sum(r == d == action for r, d in pairs)
        requested = sum(r == action for r, _ in pairs)
        detected = sum(d == action for _, d in pairs)
        scores[action] = ActionScore(
            n=requested,
            precision=hits / detected if detected else None,
            recall=hits / requested if requested else None,
            f1=2 * hits / (requested + detected),
        )
    return scores


def sus_score(answers: Sequence[int]) -> float:
    """System Usability Scale, 0..100 (odd questions are positive, even ones negative)."""
    if len(answers) != 10 or any(not 1 <= a <= 5 for a in answers):
        raise ValueError("SUS needs ten answers from 1 to 5")
    points = [a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers)]
    return sum(points) * 2.5
