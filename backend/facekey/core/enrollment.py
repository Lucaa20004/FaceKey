"""Enrollment: a pure state machine that turns frames into a user's templates.

Like the verifier it only consumes timestamped :class:`FrameFeatures`: no camera, no
web framework, no images. Flow::

    IDENTITY ─(N neutral single-face frames with an embedding)─► ACTIONS
    ACTIONS ─(every enabled action performed N times)─► DONE

Identity phase: builds the identity template and the resting blendshape levels. If a
different face shows up during the capture, the capture starts again.

Action phase: every repetition is a one-step challenge run through the real
:class:`ChallengeVerifier`. The curves are therefore recorded under the same rules and
prompts as during authentication, and only the person captured in the identity phase
can contribute them. A failed repetition is repeated; too many failures in a row for
one action end the enrollment (the user can disable that action and start again).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ActionId, score_all
from facekey.core.challenge import (
    SECURE_RNG,
    Challenge,
    ChallengeStep,
    NotEnoughActionsError,
    RandomSource,
    new_nonce,
)
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import TemplateBuilder, cosine_similarity
from facekey.core.signature import ActionCurve, ActionProfile, build_profile, curve_from_step
from facekey.core.verifier import ChallengeVerifier, FailureReason, VerifierResult


class EnrollmentPhase(StrEnum):
    """Where the enrollment is."""

    IDENTITY = "IDENTITY"
    ACTIONS = "ACTIONS"
    DONE = "DONE"
    FAILED = "FAILED"


class EnrollmentFailure(StrEnum):
    """Why an enrollment ended without a result."""

    IDENTITY_TIMEOUT = "IDENTITY_TIMEOUT"
    """Not enough neutral, single-face frames of one person in time."""
    TOO_MANY_RETRIES = "TOO_MANY_RETRIES"
    """One action failed too many times in a row (see ``EnrollmentUpdate.action``)."""


@dataclass(frozen=True)
class EnrollmentResult:
    """Everything learned about a user (numbers only; to be stored encrypted)."""

    identity_template: np.ndarray
    neutral_baseline: Mapping[str, float]
    """Mean resting level of every blendshape."""
    profiles: Mapping[ActionId, ActionProfile]
    """Calibration and signature of every enrolled action."""


@dataclass(frozen=True)
class EnrollmentUpdate:
    """What the enrollment tells the caller after each frame."""

    phase: EnrollmentPhase
    message: str
    """Text the client should display right now."""
    action: ActionId | None
    """Action being enrolled (or the one that failed); None in the other phases."""
    completed: int
    """Captured frames (IDENTITY) or repetitions of the current action (ACTIONS)."""
    required: int
    """How many of them are needed."""
    prompt_started: bool = False
    """True only on the frame where the user is asked to perform the action."""
    rep_failure: FailureReason | None = None
    """Set only on the frame where a repetition failed and has to be repeated."""
    failure: EnrollmentFailure | None = None
    result: EnrollmentResult | None = None

    @property
    def finished(self) -> bool:
        """True once the enrollment has succeeded or failed."""
        return self.phase in (EnrollmentPhase.DONE, EnrollmentPhase.FAILED)


class EnrollmentSession:
    """Guides one user through enrollment, frame by frame.

    Feed every frame to :meth:`process` in time order. Frames need an embedding at
    least as often as the verifier requires (``identity_max_gap_s``); embedding every
    frame during the IDENTITY phase makes it faster.
    """

    def __init__(
        self,
        enabled_actions: Collection[ActionId | str],
        settings: Settings,
        rng: RandomSource = SECURE_RNG,
    ) -> None:
        """Prepare to enroll ``enabled_actions`` (the ones the user can perform).

        Raises:
            NotEnoughActionsError: fewer distinct actions than a challenge needs; such a
                user can only use the PIN fallback.
        """
        enabled = {ActionId(a) for a in enabled_actions}
        if len(enabled) < settings.challenge_length:
            raise NotEnoughActionsError(
                f"{len(enabled)} enabled actions, a challenge needs {settings.challenge_length}"
            )
        self.settings = settings
        self.actions = tuple(a for a in ActionId if a in enabled)
        self.phase = EnrollmentPhase.IDENTITY
        self._rng = rng
        self._started_at: float | None = None
        self._last_ts: float | None = None
        self._restart_capture()
        self._template: np.ndarray | None = None
        self._baseline: dict[str, float] = {}
        self._profiles: dict[ActionId, ActionProfile] = {}
        self._curves: list[ActionCurve] = []
        self._failures_in_a_row = 0
        self._rep: ChallengeVerifier | None = None
        self._final: EnrollmentUpdate | None = None

    @property
    def current_action(self) -> ActionId | None:
        """The action being enrolled, or None outside the ACTIONS phase."""
        if self.phase is not EnrollmentPhase.ACTIONS:
            return None
        return self.actions[len(self._profiles)]

    def process(self, frame: FrameFeatures) -> EnrollmentUpdate:
        """Consume one frame and return progress and the message to show.

        Frames after the enrollment has finished are ignored.

        Raises:
            ValueError: if timestamps go backwards (a caller bug).
        """
        if self._final is not None:
            return self._final
        if self._last_ts is not None and frame.timestamp < self._last_ts:
            raise ValueError("frame timestamps must not go backwards")
        self._last_ts = frame.timestamp
        if self._started_at is None:
            self._started_at = frame.timestamp
        if self.phase is EnrollmentPhase.IDENTITY:
            return self._on_identity(frame, self._started_at)
        return self._on_action(frame)

    # -------------------------------------------------------- identity phase
    def _restart_capture(self) -> None:
        """Forget the captured frames and start collecting again."""
        self._builder = TemplateBuilder(self.settings.enrollment_identity_frames)
        self._first_embedding: np.ndarray | None = None
        self._neutral_frames: list[Mapping[str, float]] = []

    def _on_identity(self, frame: FrameFeatures, started_at: float) -> EnrollmentUpdate:
        """Collect neutral frames of one person; then build template and baseline."""
        message = self._capture(frame)
        if self._builder.is_complete:
            self._template = self._builder.build()
            self._baseline = {
                name: float(np.mean([b.get(name, 0.0) for b in self._neutral_frames]))
                for name in self._neutral_frames[0]
            }
            self.phase = EnrollmentPhase.ACTIONS
            return self._progress("Relax your face")
        if frame.timestamp - started_at > self.settings.enrollment_identity_timeout_s:
            return self._fail(EnrollmentFailure.IDENTITY_TIMEOUT, "Could not capture your face")
        return self._progress(message)

    def _capture(self, frame: FrameFeatures) -> str:
        """Use the frame for the template if suitable; return the message to show."""
        if frame.face_count > 1:
            return "Only one person may be visible"
        if not frame.n_faces or not frame.blendshapes:
            return "Look at the camera"
        scores = score_all(frame.blendshapes)
        if any(s >= self.settings.neutral_max_activation for s in scores.values()):
            return "Relax your face"
        if frame.embedding is not None:
            if self._first_embedding is None:
                self._first_embedding = frame.embedding
            elif (
                cosine_similarity(frame.embedding, self._first_embedding)
                < self.settings.identity_threshold
            ):
                self._restart_capture()  # someone else: never mix two people
                return "Look at the camera"
            self._builder.add(frame.embedding)
            self._neutral_frames.append(frame.blendshapes)
        return "Look at the camera"

    # ---------------------------------------------------------- action phase
    def _new_rep(self, action: ActionId, now: float) -> ChallengeVerifier:
        """A one-step challenge for the next repetition (no per-step window)."""
        s = self.settings
        delay = self._rng.uniform(s.challenge_prompt_delay_min_s, s.challenge_prompt_delay_max_s)
        challenge = Challenge(
            nonce=new_nonce(s.challenge_nonce_bytes),
            steps=(ChallengeStep(action, prompt_delay_s=delay, window_s=None),),
            created_at=now,
            expires_at=now + s.enrollment_rep_timeout_s,
        )
        return ChallengeVerifier(challenge, s, self._template)

    def _on_action(self, frame: FrameFeatures) -> EnrollmentUpdate:
        """Run the current repetition; store it or repeat it when it ends."""
        action = self.actions[len(self._profiles)]
        if self._rep is None:
            self._rep = self._new_rep(action, frame.timestamp)
        update = self._rep.process(frame)
        if update.result is None:
            return self._progress(update.message, prompt_started=update.prompt_started)
        self._rep = None
        if not update.result.passed:
            return self._on_failed_rep(update.result)
        self._failures_in_a_row = 0
        self._curves.append(curve_from_step(update.result.steps[0], self.settings))
        if len(self._curves) == self.settings.enrollment_reps_per_action:
            self._profiles[action] = build_profile(action, self._curves, self.settings)
            self._curves = []
            if len(self._profiles) == len(self.actions):
                return self._succeed()
        return self._progress("Good, relax your face")

    def _on_failed_rep(self, result: VerifierResult) -> EnrollmentUpdate:
        """Ask for the repetition again, or give up after too many failures."""
        self._failures_in_a_row += 1
        if self._failures_in_a_row >= self.settings.enrollment_max_failed_reps:
            return self._fail(
                EnrollmentFailure.TOO_MANY_RETRIES,
                "This action did not work. You can disable it and start again",
                rep_failure=result.reason,
            )
        return self._progress("Let's try that again", rep_failure=result.reason)

    # --------------------------------------------------------------- updates
    def _progress(
        self,
        message: str,
        *,
        prompt_started: bool = False,
        rep_failure: FailureReason | None = None,
    ) -> EnrollmentUpdate:
        """Build the update for an unfinished enrollment."""
        if self.phase is EnrollmentPhase.IDENTITY:
            completed, required = self._builder.count, self._builder.target_count
        else:
            completed, required = len(self._curves), self.settings.enrollment_reps_per_action
        return EnrollmentUpdate(
            phase=self.phase,
            message=message,
            action=self.current_action,
            completed=completed,
            required=required,
            prompt_started=prompt_started,
            rep_failure=rep_failure,
        )

    def _succeed(self) -> EnrollmentUpdate:
        """End the enrollment with all templates."""
        if self._template is None:
            raise RuntimeError("no identity template captured")
        self.phase = EnrollmentPhase.DONE
        reps = self.settings.enrollment_reps_per_action
        self._final = EnrollmentUpdate(
            phase=self.phase,
            message="Enrollment complete",
            action=None,
            completed=reps,
            required=reps,
            result=EnrollmentResult(self._template, self._baseline, self._profiles),
        )
        return self._final

    def _fail(
        self,
        failure: EnrollmentFailure,
        message: str,
        *,
        rep_failure: FailureReason | None = None,
    ) -> EnrollmentUpdate:
        """End the enrollment without a result."""
        progress = self._progress(message, rep_failure=rep_failure)
        self.phase = EnrollmentPhase.FAILED
        self._final = EnrollmentUpdate(
            phase=self.phase,
            message=message,
            action=progress.action,
            completed=progress.completed,
            required=progress.required,
            rep_failure=rep_failure,
            failure=failure,
        )
        return self._final
