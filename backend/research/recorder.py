"""Recording logic without camera or window: frames in, prompts out, session at the end.

Every frame is encoded and analyzed exactly as in the product. The recorded prompts are
needed later: a person reacts to what they see, so a recording can only be evaluated if
the verifier shows the same prompts at the same moments (checked in ``replay.py``).

During an authentication the driver does NOT check the identity. Otherwise recordings of
impostors would stop at the first frame and say nothing about the challenge; the identity
is evaluated from the recorded frames.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from uuid import uuid4

from facekey.api.frames import FrameProcessor
from facekey.config import Settings
from facekey.core.actions import ACTIONS, SCORE_RANGES, ActionId
from facekey.core.challenge import SECURE_RNG, RandomSource, generate_challenge
from facekey.core.enrollment import EnrollmentPhase, EnrollmentSession, EnrollmentUpdate
from facekey.core.frame_features import FrameFeatures
from facekey.core.signature import activation_thresholds
from facekey.core.verifier import ChallengeVerifier, VerifierUpdate
from research.dataset import AttackType, Kind, Label, Prompt, Session

#: Settings that influence a result; stored with every recording and report.
_RELEVANT = (
    "face_",
    "identity_",
    "enrollment_",
    "activation_",
    "signature_",
    "challenge_",
    "neutral_",
    "specificity_",
    "action_",
    "max_frame_gap_s",
    "fusion_",
)


def settings_snapshot(settings: Settings) -> dict[str, object]:
    """The settings that influence results (no keys, paths or server options)."""
    snapshot = {
        name: value
        for name, value in settings.model_dump(mode="json").items()
        if name.startswith(_RELEVANT) and not name.endswith(("_url", "_nonce_bytes"))
    }
    # The tuning in actions.py matters just as much as the settings.
    for action, limits in SCORE_RANGES.items():
        snapshot[f"range {action}"] = f"{limits.floor:g}-{limits.ceiling:g}"
        snapshot[f"conflicts {action}"] = " ".join(sorted(ACTIONS[action].conflicts))
    return snapshot


class EmbeddingSchedule:
    """When to run face recognition, by the same rule as the product's WebSocket."""

    def __init__(self, settings: Settings) -> None:
        """Start before the first frame."""
        self._settings = settings
        self._index = 0
        self._last = float("-inf")

    def wants(self, t: float, *, force: bool) -> bool:
        """Every Nth frame, after half the allowed gap, or if forced."""
        due = self._index % self._settings.identity_check_every_n_frames == 0
        late = t - self._last > self._settings.identity_max_gap_s / 2
        self._index += 1
        if force or due or late:
            self._last = t
            return True
        return False


class RecordingRandom:
    """A random source that remembers the delays it handed out."""

    def __init__(self, rng: RandomSource = SECURE_RNG) -> None:
        """Wrap ``rng``."""
        self._rng = rng
        self.delays: list[float] = []

    def sample(self, population: list, k: int) -> list:
        """Pick ``k`` distinct items in random order."""
        return self._rng.sample(population, k)

    def uniform(self, a: float, b: float) -> float:
        """Random float in [a, b], remembered."""
        value = self._rng.uniform(a, b)
        self.delays.append(value)
        return value


class EnrollmentDriver:
    """Runs the product's enrollment while recording."""

    kind = Kind.ENROLL

    def __init__(
        self,
        actions: Collection[ActionId | str],
        settings: Settings,
        rng: RandomSource = SECURE_RNG,
    ) -> None:
        """Prepare to enroll ``actions``."""
        self._random = RecordingRandom(rng)
        self._session = EnrollmentSession(actions, settings, self._random)
        self._schedule = EmbeddingSchedule(settings)
        self.update: EnrollmentUpdate | None = None

    @property
    def actions(self) -> list[ActionId]:
        """The enrolled actions."""
        return list(self._session.actions)

    @property
    def delays(self) -> list[float]:
        """Delays used so far."""
        return self._random.delays

    @property
    def thresholds(self) -> dict[ActionId, float]:
        """Calibrated thresholds, once the enrollment has succeeded."""
        result = self.update.result if self.update else None
        return activation_thresholds(result.profiles) if result else {}

    def wants_embedding(self, t: float) -> bool:
        """Every frame while the face is captured, then on schedule."""
        return self._schedule.wants(t, force=self._session.phase is EnrollmentPhase.IDENTITY)

    def feed(self, features: FrameFeatures) -> ActionId | None:
        """Process a frame; returns the action if its prompt appears now."""
        self.update = self._session.process(features)
        return self.update.action if self.update.prompt_started else None


class ChallengeDriver:
    """Runs one random challenge while recording (without the identity check)."""

    kind = Kind.AUTH
    decision = None
    """The live overlay shows a decision if there is one; here it is made offline."""

    def __init__(
        self,
        thresholds: Mapping[ActionId, float],
        settings: Settings,
        rng: RandomSource = SECURE_RNG,
    ) -> None:
        """Create a challenge from the actions the claimed person has enrolled."""
        challenge = generate_challenge(list(thresholds), settings, now=0.0, rng=rng)
        self.actions = list(challenge.actions)
        self.delays = [step.prompt_delay_s for step in challenge.steps]
        self.thresholds: dict[ActionId, float] = {}
        self._verifier = ChallengeVerifier(challenge, settings, None, thresholds)
        self.update: VerifierUpdate | None = None

    def wants_embedding(self, t: float) -> bool:
        """Never live: the evaluation computes the embeddings."""
        return False

    def feed(self, features: FrameFeatures) -> ActionId | None:
        """Process a frame; returns the action if its prompt appears now."""
        self.update = self._verifier.process(features)
        step = self._verifier.current_step
        return step.action if self.update.prompt_started and step else None


class CalibrationDriver:
    """Shows instructions on a fixed clock, whatever the current settings detect."""

    kind = Kind.CALIBRATION

    def __init__(self, settings: Settings) -> None:
        """Plan every action several times, each after a relaxed pause."""
        self.actions = list(ActionId)
        self.delays: list[float] = []
        self.thresholds: dict[ActionId, float] = {}
        self.hold_s = settings.research_calibration_hold_s
        self._relax_s = settings.research_calibration_relax_s
        self._reps = settings.research_calibration_reps
        self._shown = 0
        self.update: EnrollmentUpdate | None = None

    def wants_embedding(self, t: float) -> bool:
        """Never: only the movements are needed."""
        return False

    def feed(self, features: FrameFeatures) -> ActionId | None:
        """Advance with the clock; returns the action if its instruction appears now."""
        length = self._relax_s + self.hold_s
        slot = int(features.timestamp / length)
        done = slot >= len(self.actions) * self._reps
        action = None if done else self.actions[slot // self._reps]
        active = action is not None and features.timestamp - slot * length >= self._relax_s
        starts = active and slot >= self._shown
        if starts:
            self._shown = slot + 1
        self.update = EnrollmentUpdate(
            phase=EnrollmentPhase.DONE if done else EnrollmentPhase.ACTIONS,
            message=ACTIONS[action].instruction if active and action else "Relax your face",
            action=action,
            completed=slot % self._reps,
            required=self._reps,
            prompt_started=starts,
        )
        return action if starts else None


Driver = EnrollmentDriver | ChallengeDriver | CalibrationDriver


class Recorder:
    """Collects the frames of one session in memory; nothing is written here."""

    def __init__(
        self,
        driver: Driver,
        processor: FrameProcessor,
        settings: Settings,
    ) -> None:
        """Record what ``driver`` guides the participant through."""
        self.driver = driver
        self.frames: list[bytes] = []
        self._processor = processor
        self._settings = settings
        self._start: float | None = None
        self._timestamps: list[float] = []
        self._prompts: list[Prompt] = []
        self._embedded: list[int] = []

    @property
    def finished(self) -> bool:
        """True once the enrollment or challenge has ended."""
        return self.driver.update is not None and self.driver.update.finished

    def add(self, jpeg: bytes, now: float) -> None:
        """Analyze and keep one frame, taken at time ``now``."""
        if self._start is None:
            self._start = now
        t = now - self._start
        embed = self.driver.wants_embedding(t)
        if embed:
            self._embedded.append(len(self.frames))
        self.frames.append(jpeg)
        self._timestamps.append(t)
        action = self.driver.feed(self._processor.process(jpeg, t, embed=embed))
        if action is not None:
            self._prompts.append(Prompt(t=t, action=action))

    def session(
        self,
        participant_id: str,
        claimed_id: str | None = None,
        label: Label | None = None,
        attack_type: AttackType | None = None,
        conditions: Mapping[str, str] | None = None,
    ) -> Session:
        """Describe the finished recording."""
        now = datetime.now(UTC)
        return Session(
            id=f"{now:%Y%m%dT%H%M%S}-{uuid4().hex[:8]}",
            kind=self.driver.kind,
            participant_id=participant_id,
            claimed_id=claimed_id or participant_id,
            label=label,
            attack_type=attack_type,
            conditions=dict(conditions or {}),
            recorded_at=now.isoformat(),
            actions=self.driver.actions,
            delays=self.driver.delays,
            prompts=self._prompts,
            timestamps=self._timestamps,
            frame_sizes=[len(f) for f in self.frames],
            embedded=self._embedded,
            thresholds=self.driver.thresholds,
            settings=settings_snapshot(self._settings),
            hold_s=getattr(self.driver, "hold_s", None),
        )


def drop_embedding(features: FrameFeatures) -> FrameFeatures:
    """The same frame without identity data (for evaluating the challenge alone)."""
    return dataclasses.replace(features, embedding=None)
