"""Writes an evaluation as Markdown with tables and charts, plus CSV and JSON files."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from research.analysis import Attempt, Evaluation, System
from research.dataset import Label
from research.metrics import Rate, action_scores, equal_error_rate, error_curves, rate
from research.recorder import settings_snapshot
from research.replay import Status

# Chart colours: a colour-blind-safe pair, and greys for everything that is not data.
_BLUE, _ORANGE = "#257de0", "#f47230"
_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"


# ----------------------------------------------------------------- statistics
def of(attempts: Iterable[Attempt], label: Label) -> list[Attempt]:
    """Attempts with this label."""
    return [a for a in attempts if a.label is label]


def frr(attempts: Iterable[Attempt], system: System) -> Rate:
    """Share of genuine attempts that were denied."""
    return rate(not a.accepted[system] for a in of(attempts, Label.GENUINE))


def far(attempts: Iterable[Attempt], system: System) -> Rate:
    """Share of impostor attempts (other people) that were accepted."""
    return rate(a.accepted[system] for a in of(attempts, Label.IMPOSTOR))


def attack_rate(attempts: Iterable[Attempt], system: System) -> Rate:
    """Share of presentation attacks that were accepted (IAPAR)."""
    return rate(a.accepted[system] for a in of(attempts, Label.ATTACK))


def score_sets(e: Evaluation) -> dict[str, tuple[list[float], list[float], float | None]]:
    """Per score: genuine values, impostor values and the threshold in use."""

    def pick(value: Callable[[Attempt], float | None], attempts: Sequence[Attempt]) -> tuple:
        """Split the available values by label."""
        return tuple(
            [v for a in of(attempts, label) if (v := value(a)) is not None]
            for label in (Label.GENUINE, Label.IMPOSTOR)
        )

    # A failed challenge is a denial whatever the scores are, so it counts as 0.
    fused = pick(lambda a: a.fused_score or 0.0, e.usable)
    return {
        "Face similarity": (
            *pick(lambda a: a.similarity, e.attempts),
            e.settings.identity_threshold,
        ),
        "Expression signature": (*pick(lambda a: a.signature_score, e.attempts), None),
        "Fused score": (*fused, e.settings.fusion_threshold),
    }


def grouped(e: Evaluation) -> list[tuple[str, str, Rate, Rate]]:
    """(category, value, FRR, FAR) for every recording condition and group of people."""
    rows = []
    genuine = of(e.usable, Label.GENUINE)
    for key in sorted({k for a in genuine for k in a.conditions}):
        for value in sorted({a.conditions[key] for a in genuine if key in a.conditions}):
            some = [a for a in e.usable if a.conditions.get(key) == value]
            rows.append((key, value, frr(some, System.FULL), far(some, System.FULL)))
    for key in sorted({k for p in e.participants.values() for k in p.groups}):
        for value in sorted({p.groups[key] for p in e.participants.values() if key in p.groups}):
            ids = {i for i, p in e.participants.items() if p.groups.get(key) == value}
            some = [a for a in e.usable if a.claimed_id in ids]
            rows.append((f"group: {key}", value, frr(some, System.FULL), far(some, System.FULL)))
    return rows


# --------------------------------------------------------------------- charts
def _style(ax: Axes) -> None:
    """Recessive axes and grid."""
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(length=0, colors=_MUTED, labelsize=9)
    ax.title.set_color(_INK)


def _draw_rates(ax: Axes, title: str, rates: Sequence[Rate]) -> None:
    """One dot with its 95 % interval per row."""
    for y, r in enumerate(rates):
        if r.interval is None or r.value is None:
            ax.text(0.02, y, "no data", va="center", color=_MUTED, fontsize=9)
            continue
        ax.plot(r.interval, (y, y), color=_BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(r.value, y, "o", color=_BLUE, markersize=9, markeredgecolor="white", mew=1.5)
        ax.text(
            r.value, y - 0.2, f"{r.value:.1%}", ha="center", va="bottom", color=_INK, fontsize=9
        )
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(len(rates) - 0.5, -0.6)
    ax.xaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
    _style(ax)


def rates_chart(rows: Sequence[str], panels: Sequence[tuple[str, Sequence[Rate]]]) -> Figure:
    """Panels side by side with common rows."""
    figure = Figure(figsize=(3.3 * len(panels) + 1.2, 0.55 * len(rows) + 1.1), layout="constrained")
    axes = figure.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    for ax, (title, rates) in zip(axes, panels, strict=True):
        _draw_rates(ax, title, rates)
    axes[0].set_yticks(range(len(rows)), rows)
    axes[0].tick_params(axis="y", colors=_INK)
    return figure


def curves_chart(e: Evaluation) -> Figure | None:
    """FAR and FRR against the threshold for every score that has data."""
    sets = {k: v for k, v in score_sets(e).items() if v[0] and v[1]}
    if not sets:
        return None
    figure = Figure(figsize=(3.6 * len(sets), 3.1), layout="constrained")
    axes = figure.subplots(1, len(sets), sharey=True, squeeze=False)[0]
    for ax, (name, (genuine, impostor, threshold)) in zip(axes, sets.items(), strict=True):
        t, far_values, frr_values = error_curves(genuine, impostor)
        # Close the curves at both ends, where everybody or nobody is accepted.
        low, high = min(t[0], 0.0), 1.0
        x = np.concatenate([[low], t[:-1], [max(high, t[-2])]])
        for values, start, colour, label in (
            (far_values, 1.0, _BLUE, "Impostors accepted (FAR)"),
            (frr_values, 0.0, _ORANGE, "Genuine users denied (FRR)"),
        ):
            y = np.concatenate([[start], values])
            ax.step(x, y, where="pre", color=colour, linewidth=2, label=label)
        if threshold is not None:
            ax.axvline(threshold, color=_MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
            ax.text(
                threshold, 1.03, f"in use: {threshold:g}", color=_MUTED, fontsize=8, ha="center"
            )
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold", pad=16)
        ax.set_xlabel("Threshold", color=_MUTED, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
        _style(ax)
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    return figure


def _save(figure: Figure, folder: Path, name: str) -> str:
    """Save as PNG (report) and PDF (paper); returns the Markdown for the image."""
    figure.savefig(folder / f"{name}.png", dpi=200, facecolor="white")
    figure.savefig(folder / f"{name}.pdf", facecolor="white")
    return f"![{name.replace('_', ' ')}]({name}.png)"


# ------------------------------------------------------------------- Markdown
def _cell(value: object) -> str:
    """Text of a table cell; free text cannot break the table."""
    if value is None:
        return "–"
    text = f"{value:.2f}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """A Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(_cell(c) for c in line) + " |" for line in lines)


def _percent(value: float | None) -> str:
    """A percentage, or a dash."""
    return "–" if value is None else f"{value:.1%}"


def warnings(e: Evaluation) -> list[str]:
    """What a reader must know before trusting the numbers."""
    found = []
    if e.settings.challenge_step_window_s is None:
        found.append(
            "The per-step time limit is **disabled** (`FACEKEY_CHALLENGE_STEP_WINDOW_S`). "
            "These are not final results."
        )
    counts = {
        status: sum(a.status is status for a in e.attempts)
        for status in (Status.MISALIGNED, Status.INCONCLUSIVE)
    }
    if counts[Status.MISALIGNED]:
        found.append(
            f"{counts[Status.MISALIGNED]} of {len(e.attempts)} attempts were left out: with the "
            "current settings the prompts would appear at other moments than in the recording."
        )
    if counts[Status.INCONCLUSIVE]:
        found.append(
            f"{counts[Status.INCONCLUSIVE]} of {len(e.attempts)} attempts were left out: the "
            "recording ends before a verdict."
        )
    if e.skipped:
        found.append(f"{len(e.skipped)} sessions were skipped: no usable enrollment.")
    if n := sum(p.discarded for p in e.participants.values()):
        found.append(
            f"{n} recordings were discarded before saving. The reasons should be technical."
        )
    for name, values in e.changed_settings.items():
        now = settings_snapshot(e.settings)[name]
        found.append(
            f"`{name}` is now {now}, but some recordings used {', '.join(sorted(values))}."
        )
    return found


def _systems_section(e: Evaluation, folder: Path) -> list[str]:
    """E1 to E3: the three systems on the same attempts."""
    attempts = e.usable
    measures = [
        ("Genuine users denied (FRR)", frr),
        ("Impostors accepted (FAR)", far),
        ("Attacks accepted (IAPAR)", attack_rate),
    ]
    systems = list(System)
    panels = [(title, [measure(attempts, s) for s in systems]) for title, measure in measures]
    impostors = of(attempts, Label.IMPOSTOR)
    n_cross = sum(a.cross for a in impostors)
    eer = [
        (name, len(g), len(i), _percent(equal_error_rate(g, i)), "–" if t is None else t)
        for name, (g, i, t) in score_sets(e).items()
    ]
    curves = curves_chart(e)
    return [
        "## E1–E3: face only, + challenge, full system",
        table(
            ["System", *(title for title, _ in measures)],
            [(s, *(rates[i] for _, rates in panels)) for i, s in enumerate(systems)],
        ),
        _save(rates_chart(systems, panels), folder, "systems"),
        f"Lower is better everywhere. Impostors: {len(impostors)} attempts, of which {n_cross} "
        "are cross comparisons (a genuine session evaluated against another person's templates).",
        "### Equal error rate of each score",
        table(["Score", "Genuine", "Impostor", "EER", "Threshold in use"], eer),
        "The signature is scored here on every passed challenge, whoever the face belongs to: it "
        "shows how well the movement alone tells people apart. A failed challenge counts as fused "
        "score 0.",
        *([_save(curves, folder, "thresholds")] if curves else []),
    ]


def _liveness_section(e: Evaluation) -> list[str]:
    """Presentation attack detection by the challenge alone (ISO/IEC 30107-3 terms)."""
    judged = [a for a in e.attempts if a.challenge_status is Status.OK]
    attacks = of(judged, Label.ATTACK)
    types = sorted({a.attack_type for a in attacks if a.attack_type})
    by_type = {t: rate(a.challenge_passed for a in attacks if a.attack_type == t) for t in types}
    accepted = of(e.usable, Label.ATTACK)
    rows = [
        (t, r, rate(a.accepted[System.FULL] for a in accepted if a.attack_type == t))
        for t, r in by_type.items()
    ]
    bpcer = rate(not a.challenge_passed for a in of(judged, Label.GENUINE))
    worst = max((r.value for r in by_type.values() if r.value is not None), default=None)
    return [
        "## Attack detection (ISO/IEC 30107-3)",
        "Here the challenge is judged alone, without looking at the identity.",
        f"- **BPCER** (real people rejected): {bpcer}",
        f"- **APCER** (worst attack type): {_percent(worst)}",
        table(["Attack type", "APCER (challenge alone)", "Accepted by full system"], rows)
        if rows
        else "No attack recordings yet.",
    ]


def _actions_section(e: Evaluation) -> list[str]:
    """Detection quality per action."""
    scores = action_scores(e.detections)
    rows = [(a, s.n, s.precision, s.recall, s.f1) for a, s in scores.items()]
    return [
        "## Action detection",
        table(["Action", "Requested", "Precision", "Recall", "F1"], rows) if rows else "No data.",
        "From genuine sessions, assuming that the participants did what was asked.",
    ]


def _groups_section(e: Evaluation, folder: Path) -> list[str]:
    """E4 robustness and E5 fairness."""
    rows = grouped(e)
    if not rows:
        text = "No conditions or groups were recorded."
        return ["## E4–E5: robustness and fairness", text]
    names = [f"{key} = {value}" for key, value, _, _ in rows]
    panels = [
        ("Genuine users denied (FRR)", [r[2] for r in rows]),
        ("Impostors accepted (FAR)", [r[3] for r in rows]),
    ]
    return [
        "## E4–E5: robustness and fairness",
        "Full system, by recording condition and by self-reported group of the claimed person. "
        "Overlapping intervals mean that the data does not show a difference, not that there is "
        "none.",
        table(
            ["Condition or group", "FRR", "FAR"], zip(names, *(p[1] for p in panels), strict=True)
        ),
        _save(rates_chart(names, panels), folder, "groups"),
    ]


def _usability_section(e: Evaluation) -> list[str]:
    """E6: time and questionnaire."""
    times = [
        a.duration_s
        for a in of(e.usable, Label.GENUINE)
        if a.accepted[System.FULL] and a.duration_s is not None
    ]
    sus = e.sus_scores
    outcomes = [o for person in e.enrollments.values() for o in person]
    return [
        "## E6: usability",
        "- **Authentication time** (accepted genuine attempts): "
        + (
            f"median {np.median(times):.1f} s, 90 % within {np.quantile(times, 0.9):.1f} s "
            f"(n = {len(times)}; goal: 5–8 s)"
            if times
            else "no data"
        ),
        "- **System Usability Scale** (0–100): "
        + (f"mean {np.mean(sus):.1f} (n = {len(sus)})" if sus else "no answers yet"),
        "- **Enrollments that failed**: " + str(rate(o == "FAILED" for o in outcomes)),
    ]


# --------------------------------------------------------------------- output
def _write_attempts(e: Evaluation, path: Path) -> None:
    """One line per attempt, for own analyses."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        names = ("session", "participant", "claimed", "label", "attack_type", "cross", "status")
        scores = ("failure", "similarity", "signature", "fused", "challenge_passed", "duration_s")
        writer.writerow([*names, *(s.name.lower() for s in System), *scores, "conditions"])
        for a in e.attempts:
            writer.writerow(
                [
                    a.session_id,
                    a.participant_id,
                    a.claimed_id,
                    a.label,
                    a.attack_type,
                    a.cross,
                    a.status,
                    *(a.accepted.get(s) for s in System),
                    a.failure,
                    a.similarity,
                    a.signature_score,
                    a.fused_score,
                    a.challenge_passed,
                    a.duration_s,
                    json.dumps(dict(a.conditions)),
                ]
            )


def write_report(e: Evaluation, folder: Path, title: str = "FaceKey evaluation") -> Path:
    """Create ``report.md`` with its charts and data files in the new ``folder``."""
    folder.mkdir(parents=True)
    counts = ", ".join(
        f"{sum(a.label is label and not a.cross for a in e.attempts)} {label}" for label in Label
    )
    notes = warnings(e)
    parts = [
        f"# {title}",
        f"{len(e.participants)} participants; recorded attempts: {counts}. Rates are given with "
        "95 % Wilson intervals. The intervals treat attempts as independent; several attempts of "
        "the same person are not, so the real uncertainty is larger.",
        *(["**Before using these numbers:**", "\n".join(f"- {n}" for n in notes)] if notes else []),
        *_systems_section(e, folder),
        *_liveness_section(e),
        *_actions_section(e),
        *_groups_section(e, folder),
        *_usability_section(e),
        "`attempts.csv` lists every attempt; `settings.json` holds the settings used.",
    ]
    _write_attempts(e, folder / "attempts.csv")
    (folder / "settings.json").write_text(
        json.dumps(settings_snapshot(e.settings), indent=2), encoding="utf-8"
    )
    path = folder / "report.md"
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path
