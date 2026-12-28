"""Recorded sessions on disk, and the rules about consent and deletion.

Layout (``data/`` is gitignored)::

    participants/<id>.json          consent, optional self-reported groups, SUS answers
    sessions/<id>/session.json      who, what, prompts and timestamps
    sessions/<id>/frames.mjpg       the JPEG frames, one after the other
    sessions/<id>/features.npz      cache of the face analysis (can be re-created)
    reports/                        results of scripts/evaluate.py

Participants are known by a code such as ``P01``, never by name.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, model_validator

from facekey.core.actions import ActionId

#: Codes are also used as file names, so nothing else is allowed in them.
ParticipantId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{1,15}$")]


class ConsentError(PermissionError):
    """The required consent is not on file."""


class Kind(StrEnum):
    """What was recorded."""

    CALIBRATION = "calibration"
    """Instructions on a fixed clock, for tuning only."""
    ENROLL = "enroll"
    AUTH = "auth"


class Role(StrEnum):
    """What a participant's recordings are used for. Never both."""

    TEST = "test"
    TUNING = "tuning"
    """Used to choose the settings, therefore left out of the results."""


class Label(StrEnum):
    """Who really was in front of the camera during an authentication."""

    GENUINE = "genuine"
    IMPOSTOR = "impostor"
    """Another person using their own face."""
    ATTACK = "attack"
    """A presentation attack with an artefact of the claimed person."""


class AttackType(StrEnum):
    """Presentation attack instruments."""

    PRINTED_PHOTO = "printed_photo"
    SCREEN_PHOTO = "screen_photo"
    VIDEO_REPLAY = "video_replay"
    MASK = "mask"
    DEEPFAKE = "deepfake"


class Consent(BaseModel):
    """What a participant agreed to, and when."""

    version: str
    given_at: str
    attacks: bool = False
    """Photos, videos or masks of them may be used for attack recordings."""
    deepfake: bool = False
    """A deepfake of them may be used (deleted afterwards)."""


class Participant(BaseModel):
    """One person, by code."""

    id: ParticipantId
    consent: Consent
    role: Role = Role.TEST
    groups: dict[str, str] = {}
    """Optional and self-reported, for the fairness analysis, e.g. ``{"age": "18-29"}``."""
    sus: list[int] | None = Field(None, min_length=10, max_length=10)
    """Answers (1..5) to the System Usability Scale."""
    discarded: int = 0
    """Recordings that were not kept. Reported, because discarding can bias results."""


class Prompt(BaseModel):
    """An instruction that was shown during the recording."""

    t: float
    action: ActionId


class Session(BaseModel):
    """Everything about one recording except the images. Times are seconds since frame 0."""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    kind: Kind
    participant_id: ParticipantId
    """The person in front of the camera (or presenting the attack)."""
    claimed_id: ParticipantId
    """The enrolled person they claim to be."""
    label: Label | None = None
    attack_type: AttackType | None = None
    conditions: dict[str, str] = {}
    """For the robustness analysis, e.g. ``{"light": "dim"}``."""
    recorded_at: str
    actions: list[ActionId]
    """Challenge sequence, or the enrolled actions."""
    delays: list[float]
    """The random delays before the prompts, in order of use."""
    prompts: list[Prompt]
    timestamps: list[float]
    frame_sizes: list[int]
    """Length in bytes of each JPEG in ``frames.mjpg``."""
    embedded: list[int] = []
    """Frames on which face recognition ran during the recording."""
    thresholds: dict[ActionId, float] = {}
    """Enrollment only: the calibrated activation thresholds."""
    settings: dict[str, object] = {}
    """Settings in force during the recording."""
    hold_s: float | None = None
    """Calibration only: how long each action was to be held."""

    @model_validator(mode="after")
    def _check(self) -> Session:
        """Refuse combinations that would end up in the wrong statistics."""
        if len(self.timestamps) != len(self.frame_sizes):
            raise ValueError("every frame needs a timestamp")
        if (self.kind is Kind.AUTH) != (self.label is not None):
            raise ValueError("authentications, and only they, need a label")
        if (self.label is Label.ATTACK) != (self.attack_type is not None):
            raise ValueError("attacks, and only attacks, need an attack type")
        if (self.kind is Kind.CALIBRATION) != (self.hold_s is not None):
            raise ValueError("calibrations, and only they, need a hold time")
        same = self.participant_id == self.claimed_id
        if self.label is Label.IMPOSTOR and same:
            raise ValueError("an impostor claims to be somebody else")
        if self.label in (None, Label.GENUINE) and not same:
            raise ValueError("a genuine user claims to be themselves")
        return self


class Dataset:
    """The recordings below one folder."""

    def __init__(self, root: Path) -> None:
        """Use ``root``; folders are created when something is saved."""
        self.root = root

    # ---------------------------------------------------------- participants
    def _participant_path(self, participant_id: str) -> Path:
        """File of a participant."""
        return self.root / "participants" / f"{participant_id}.json"

    def save_participant(self, participant: Participant) -> None:
        """Create or update a participant."""
        path = self._participant_path(participant.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(participant.model_dump_json(indent=2), encoding="utf-8")

    def participants(self) -> dict[str, Participant]:
        """All participants by code."""
        paths = sorted((self.root / "participants").glob("*.json"))
        found = [Participant.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
        return {p.id: p for p in found}

    def participant(self, participant_id: str) -> Participant:
        """One participant; raises :class:`ConsentError` if there is no consent on file."""
        found = self.participants().get(participant_id)
        if found is None:
            raise ConsentError(f"no consent on file for {participant_id}")
        return found

    def require_consent(
        self, participant_id: str, claimed_id: str, attack_type: AttackType | None = None
    ) -> None:
        """Raise :class:`ConsentError` unless everybody involved agreed to this recording."""
        self.participant(participant_id)
        claimed = self.participant(claimed_id).consent
        if attack_type is AttackType.DEEPFAKE and not claimed.deepfake:
            raise ConsentError(f"{claimed_id} has not agreed to deepfakes")
        if attack_type not in (None, AttackType.DEEPFAKE) and not claimed.attacks:
            raise ConsentError(f"{claimed_id} has not agreed to attack recordings")

    # -------------------------------------------------------------- sessions
    def session_dir(self, session_id: str) -> Path:
        """Folder of a session."""
        return self.root / "sessions" / session_id

    def save_session(self, session: Session, frames: Sequence[bytes]) -> Path:
        """Write a recording; checks the consent once more, right before writing."""
        self.require_consent(session.participant_id, session.claimed_id, session.attack_type)
        if [len(f) for f in frames] != session.frame_sizes:
            raise ValueError("frames do not belong to this session")
        folder = self.session_dir(session.id)
        folder.mkdir(parents=True)
        try:
            (folder / "frames.mjpg").write_bytes(b"".join(frames))
            (folder / "session.json").write_text(session.model_dump_json(), encoding="utf-8")
        except BaseException:
            shutil.rmtree(folder)  # never leave images behind without their description
            raise
        return folder

    def sessions(self) -> list[Session]:
        """All sessions, oldest first."""
        paths = (self.root / "sessions").glob("*/session.json")
        found = [Session.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
        return sorted(found, key=lambda s: (s.recorded_at, s.id))

    def frames(self, session: Session) -> Iterator[bytes]:
        """The JPEG frames of a session, in order."""
        with (self.session_dir(session.id) / "frames.mjpg").open("rb") as file:
            for size in session.frame_sizes:
                data = file.read(size)
                if len(data) != size:
                    raise ValueError(f"recording {session.id} is incomplete")
                yield data

    # -------------------------------------------------------------- deletion
    def _delete_sessions(self, sessions: list[Session]) -> int:
        """Delete the folders of these sessions."""
        for session in sessions:
            shutil.rmtree(self.session_dir(session.id))
        return len(sessions)

    def delete_participant(self, participant_id: str) -> int:
        """Withdraw consent: delete the person and every recording they are involved in.

        Returns the number of deleted sessions.
        """
        self.participant(participant_id)
        involved = [
            s for s in self.sessions() if participant_id in (s.participant_id, s.claimed_id)
        ]
        n = self._delete_sessions(involved)
        self._participant_path(participant_id).unlink()
        return n

    def delete_attacks(self, attack_type: AttackType) -> int:
        """Delete all recordings of one attack type (deepfakes, once evaluated)."""
        return self._delete_sessions([s for s in self.sessions() if s.attack_type is attack_type])
