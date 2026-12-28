"""What has to be recorded with every participant, and what is still missing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from research.dataset import AttackType, Dataset, Kind, Label, Participant, Role, Session

#: The only allowed conditions. A typo would silently create another group in the report.
CONDITIONS: Mapping[str, tuple[str, ...]] = {
    "light": ("normal", "dim"),
    "distance": ("normal", "far"),
    "angle": ("front", "side"),
}


@dataclass(frozen=True)
class Block:
    """Genuine attempts under one condition."""

    conditions: Mapping[str, str]
    count: int
    instruction: str
    """What the experimenter has to prepare."""


#: One thing is changed at a time, and only that one is noted, so that "light = normal"
#: is compared with "light = dim" and not with a mixture of everything else.
GENUINE_PLAN: tuple[Block, ...] = (
    Block(
        {"light": "normal", "distance": "normal", "angle": "front"},
        10,
        "Normal light, 50-70 cm from the camera, looking straight at it.",
    ),
    Block({"light": "dim"}, 3, "Dim the light. Same distance, looking straight ahead."),
    Block({"distance": "far"}, 3, "Normal light. Move back to about 120 cm."),
    Block({"angle": "side"}, 3, "Normal light and distance. Turn the head about 20 degrees."),
)
#: Attempts of each attack type against every person who agreed to it. Masks and
#: deepfakes are optional and therefore not listed as missing.
ATTACK_TYPES = (AttackType.PRINTED_PHOTO, AttackType.SCREEN_PHOTO, AttackType.VIDEO_REPLAY)
ATTACKS_PER_TYPE = 3


def check_conditions(conditions: Mapping[str, str]) -> None:
    """Raise ``ValueError`` for anything that is not in :data:`CONDITIONS`."""
    for key, value in conditions.items():
        if value not in CONDITIONS.get(key, ()):
            allowed = "; ".join(f"{k}={'/'.join(v)}" for k, v in CONDITIONS.items())
            raise ValueError(f"unknown condition {key}={value}. Allowed: {allowed}")


@dataclass(frozen=True)
class Progress:
    """Recordings of one participant so far."""

    participant: Participant
    calibrated: bool
    enrolled: bool
    genuine: tuple[int, ...]
    """Attempts per block of :data:`GENUINE_PLAN`."""
    attacks: Mapping[AttackType, int]
    """Attacks on this person, by anybody."""

    @property
    def next_block(self) -> int | None:
        """Index of the first unfinished block of genuine attempts."""
        pairs = zip(self.genuine, GENUINE_PLAN, strict=True)
        return next((i for i, (n, block) in enumerate(pairs) if n < block.count), None)

    @property
    def missing(self) -> list[str]:
        """What still has to be done, in the right order."""
        if self.participant.role is Role.TUNING:
            return [] if self.calibrated else ["calibration"]
        todo = [] if self.enrolled else ["enrollment"]
        for n, block in zip(self.genuine, GENUINE_PLAN, strict=True):
            if n < block.count:
                name = " ".join(f"{k}={v}" for k, v in block.conditions.items())
                todo.append(f"genuine {n}/{block.count} ({name})")
        if not self.participant.sus:
            todo.append("questionnaire")
        if self.participant.consent.attacks:
            todo += [
                f"{kind} {self.attacks[kind]}/{ATTACKS_PER_TYPE}"
                for kind in ATTACK_TYPES
                if self.attacks[kind] < ATTACKS_PER_TYPE
            ]
        return todo


def progress(participant: Participant, sessions: Sequence[Session]) -> Progress:
    """Compare a participant's recordings with the plan.

    Every saved attempt counts, whether it was accepted or denied. Repeating only the
    failures would make the system look better than it is.
    """
    own = [s for s in sessions if s.claimed_id == participant.id]
    genuine = [s.conditions for s in own if s.label is Label.GENUINE]
    return Progress(
        participant=participant,
        calibrated=any(s.kind is Kind.CALIBRATION for s in own),
        enrolled=any(s.kind is Kind.ENROLL and s.thresholds for s in own),
        genuine=tuple(genuine.count(dict(block.conditions)) for block in GENUINE_PLAN),
        attacks=Counter(s.attack_type for s in own if s.attack_type),
    )


def overview(dataset: Dataset) -> str:
    """One line per participant with what is missing."""
    sessions = dataset.sessions()
    lines = []
    for code, participant in dataset.participants().items():
        state = progress(participant, sessions)
        role = " [tuning]" if participant.role is Role.TUNING else ""
        lines.append(f"{code}{role}: " + (", ".join(state.missing) or "complete"))
    if not lines:
        return "No participants yet."
    n = sum(s.label is Label.IMPOSTOR for s in sessions)
    return "\n".join(["Still missing:", *lines, f"Recorded impostor attempts: {n}"])
