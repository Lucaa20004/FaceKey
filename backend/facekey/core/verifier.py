"""Challenge verifier: a pure state machine over timestamped :class:`FrameFeatures`.

No camera, no web framework, no model: it only consumes per-frame numbers, so it is
fully testable with synthetic data and the evaluation harness can replay recordings
through exactly the same code.

Flow for each step of the challenge::

    WAIT_NEUTRAL ─(neutral for neutral_min_duration_s)─► DELAY
    DELAY ─(neutral for the step's random prompt delay)─► ACTION   (prompt is shown)
    ACTION ─(target ≥ threshold within window, held for action_min_hold_s)─► RETURN_NEUTRAL

The per-step window is currently DISABLED by default (``challenge_step_window_s`` is
``None``): a step then waits until the overall challenge expiry. See config.py.
    RETURN_NEUTRAL ─(neutral again)─► DELAY of next step, or PASSED after the last step

Before the first step (when an identity template is given) the state is IDENTIFYING
until a frame with a matching embedding arrives.

Checked on every frame, in any state: challenge expiry, stalled stream (frame gap),
exactly one face (max of MediaPipe and InsightFace counts), face not lost for long,
identity of every embedding frame, and identity checked often enough.

Any failed check ends the challenge immediately with a :class:`FailureReason`.
Timestamps must come from the SERVER's monotonic clock (never from the client).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from facekey.config import Settings
from facekey.core.actions import ACTIONS, ActionId, max_conflict, score_all
from facekey.core.challenge import Challenge, ChallengeStep
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import cosine_similarity, l2_normalize


class VerifierState(StrEnum):
    """Where the verifier is in the challenge."""

    IDENTIFYING = "IDENTIFYING"
    WAIT_NEUTRAL = "WAIT_NEUTRAL"
    DELAY = "DELAY"
    ACTION = "ACTION"
    RETURN_NEUTRAL = "RETURN_NEUTRAL"
    PASSED = "PASSED"
    FAILED = "FAILED"


class FailureReason(StrEnum):
    """Why a challenge failed."""

    EXPIRED = "EXPIRED"
    """The challenge's overall time limit ran out."""
    FRAME_GAP = "FRAME_GAP"
    """Frames stopped arriving for too long (stalled or throttled stream)."""
    MULTIPLE_FACES = "MULTIPLE_FACES"
    """More than one face was visible."""
    FACE_LOST = "FACE_LOST"
    """No face was visible for too long."""
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    """A frame's face did not match the enrolled identity."""
    IDENTITY_NOT_CHECKED = "IDENTITY_NOT_CHECKED"
    """No identity embedding arrived for too long."""
    NO_NEUTRAL = "NO_NEUTRAL"
    """The face did not become (or return to) neutral in time."""
    TOO_FAST = "TOO_FAST"
    """The movement started implausibly soon after the prompt (pre-recorded?)."""
    WRONG_ACTION = "WRONG_ACTION"
    """A different action was performed instead of the requested one."""
    NOT_SPECIFIC = "NOT_SPECIFIC"
    """Conflicting actions were also active ('every face at once')."""
    TIMEOUT = "TIMEOUT"
    """The requested action did not reach its threshold within the time window.

    Never raised while the per-step window is disabled; a non-moving face then
    ends with EXPIRED instead.
    """


#: Text shown to the user in each waiting state (ACTION shows the step's instruction).
MESSAGES: dict[VerifierState, str] = {
    VerifierState.IDENTIFYING: "Look at the camera",
    VerifierState.WAIT_NEUTRAL: "Relax your face",
    VerifierState.DELAY: "Get ready...",
    VerifierState.RETURN_NEUTRAL: "Relax your face",
    VerifierState.PASSED: "Verified",
    VerifierState.FAILED: "Verification failed",
}


@dataclass(frozen=True)
class StepResult:
    """How one challenge step was performed (input for the behavior layer, Phase 4)."""

    action: ActionId
    prompt_time: float
    onset_time: float
    """First frame where the target action left neutral."""
    reached_time: float
    """First frame where the target action reached its threshold."""
    completed_time: float
    """When the face was neutral again after the action."""
    peak_score: float
    max_conflict: float
    """Highest conflicting-action score seen while the action was active."""
    curve: tuple[tuple[float, float], ...]
    """(seconds since prompt, target score) from the prompt until neutral again."""

    @property
    def reaction_time_s(self) -> float:
        """Seconds from prompt to the start of the movement."""
        return self.onset_time - self.prompt_time


@dataclass(frozen=True)
class VerifierResult:
    """Final outcome of a challenge."""

    passed: bool
    nonce: str
    reason: FailureReason | None
    detail: str
    steps: tuple[StepResult, ...]
    """Completed steps (all of them if passed)."""
    identity_similarities: tuple[float, ...]
    """Cosine similarity of every identity check (for the fused score, Phase 4)."""
    duration_s: float


@dataclass(frozen=True)
class VerifierUpdate:
    """What the verifier tells the caller after each frame."""

    state: VerifierState
    step_index: int
    """Current step (0-based); equals ``n_steps`` once passed."""
    n_steps: int
    message: str
    """Text the client should display right now."""
    prompt_started: bool
    """True only on the frame where a new action prompt was issued."""
    scores: Mapping[ActionId, float] | None
    """Action scores of this frame (for the dev debug overlay); None if no face data."""
    result: VerifierResult | None

    @property
    def finished(self) -> bool:
        """True once the challenge has passed or failed."""
        return self.result is not None


class ChallengeVerifier:
    """Checks, frame by frame, that one challenge is performed correctly.

    Create one per challenge and feed every frame to :meth:`process` in time order.
    """

    def __init__(
        self,
        challenge: Challenge,
        settings: Settings,
        identity_template: np.ndarray | None = None,
        thresholds: Mapping[ActionId, float] | None = None,
    ) -> None:
        """Prepare to verify ``challenge``.

        Args:
            challenge: The server-issued challenge.
            settings: Timing and threshold configuration.
            identity_template: Enrolled identity template. ``None`` disables the
                identity checks; only for experiments/tests, the product always passes one.
            thresholds: Per-user activation threshold per action (Phase 4). Missing
                actions use ``settings.activation_threshold_min``.
        """
        if not challenge.steps:
            raise ValueError("challenge has no steps")
        self.challenge = challenge
        self.settings = settings
        self._template = None if identity_template is None else l2_normalize(identity_template)
        self._thresholds = {a: settings.activation_threshold_min for a in ActionId}
        self._thresholds.update(thresholds or {})
        for action, value in self._thresholds.items():
            if not settings.neutral_max_activation < value <= 1.0:
                raise ValueError(f"threshold for {action} must be in (neutral level, 1]")

        self.state = (
            VerifierState.IDENTIFYING if self._template is not None else VerifierState.WAIT_NEUTRAL
        )
        self.step_index = 0
        self._result: VerifierResult | None = None
        self._steps: list[StepResult] = []
        self._similarities: list[float] = []
        # Clocks (None until the first frame).
        self._started_at: float | None = None
        self._last_ts: float | None = None
        self._last_face_ts = 0.0
        self._last_identity_ts = 0.0
        self._state_since = 0.0
        self._neutral_since: float | None = None
        self._reset_step()

    # ------------------------------------------------------------ public API
    @property
    def current_step(self) -> ChallengeStep | None:
        """The step being performed, or None once all steps are done."""
        if self.step_index < len(self.challenge.steps):
            return self.challenge.steps[self.step_index]
        return None

    @property
    def result(self) -> VerifierResult | None:
        """Final result, once finished."""
        return self._result

    def process(self, frame: FrameFeatures) -> VerifierUpdate:
        """Consume one frame and return the current state and message.

        Frames after the challenge has finished are ignored.

        Raises:
            ValueError: if timestamps go backwards (a caller bug).
        """
        if self._result is not None:
            return self._update(None, prompt_started=False)
        ts = frame.timestamp
        failure = self._check_stream(ts) or self._check_faces_and_identity(frame, ts)
        if failure is not None:
            return self._fail(*failure, ts=ts)
        if self.state is VerifierState.IDENTIFYING or not frame.n_faces or not frame.blendshapes:
            # Frames without MediaPipe face data never advance the challenge.
            return self._update(None, prompt_started=False)
        scores = score_all(frame.blendshapes)
        return self._advance(scores, ts)

    # ------------------------------------------------------- per-frame checks
    def _check_stream(self, ts: float) -> tuple[FailureReason, str] | None:
        """Timestamp order, frame gaps and challenge expiry."""
        if self._last_ts is None:
            self._started_at = self._last_ts = ts
            self._last_face_ts = self._last_identity_ts = self._state_since = ts
        elif ts < self._last_ts:
            raise ValueError("frame timestamps must not go backwards")
        elif ts - self._last_ts > self.settings.max_frame_gap_s:
            return FailureReason.FRAME_GAP, f"{ts - self._last_ts:.2f}s without frames"
        self._last_ts = ts
        if self.challenge.is_expired(ts):
            return FailureReason.EXPIRED, "challenge expired"
        return None

    def _check_faces_and_identity(
        self, frame: FrameFeatures, ts: float
    ) -> tuple[FailureReason, str] | None:
        """Exactly one face, face not lost too long, and identity continuity."""
        if frame.face_count > 1:
            return FailureReason.MULTIPLE_FACES, f"{frame.face_count} faces visible"
        if frame.n_faces == 0 or not frame.blendshapes:
            if ts - self._last_face_ts > self.settings.face_lost_max_s:
                return FailureReason.FACE_LOST, "no face visible"
        else:
            self._last_face_ts = ts
        if self._template is None:
            return None
        if frame.embedding is not None:
            similarity = cosine_similarity(frame.embedding, self._template)
            self._similarities.append(similarity)
            if similarity < self.settings.identity_threshold:
                return FailureReason.IDENTITY_MISMATCH, f"similarity {similarity:.2f}"
            self._last_identity_ts = ts
            if self.state is VerifierState.IDENTIFYING:
                self._enter(VerifierState.WAIT_NEUTRAL, ts)
        elif ts - self._last_identity_ts > self.settings.identity_max_gap_s:
            return FailureReason.IDENTITY_NOT_CHECKED, "no identity check for too long"
        return None

    # ---------------------------------------------------------- state machine
    def _advance(self, scores: dict[ActionId, float], ts: float) -> VerifierUpdate:
        """Run the handler of the current state."""
        neutral = all(s < self.settings.neutral_max_activation for s in scores.values())
        handler = {
            VerifierState.WAIT_NEUTRAL: self._on_wait_neutral,
            VerifierState.DELAY: self._on_delay,
            VerifierState.ACTION: self._on_action,
            VerifierState.RETURN_NEUTRAL: self._on_return_neutral,
        }[self.state]
        return handler(scores, neutral, ts)

    def _on_wait_neutral(
        self, scores: dict[ActionId, float], neutral: bool, ts: float
    ) -> VerifierUpdate:
        """Wait until the face has been relaxed long enough, then start the delay."""
        if self._held_neutral(neutral, ts):
            self._enter(VerifierState.DELAY, ts)
        elif not neutral and ts - self._state_since > self.settings.neutral_timeout_s:
            return self._fail(FailureReason.NO_NEUTRAL, "face never relaxed", ts=ts)
        return self._update(scores, prompt_started=False)

    def _on_delay(self, scores: dict[ActionId, float], neutral: bool, ts: float) -> VerifierUpdate:
        """Stay neutral for the random delay, then issue the prompt."""
        step = self._require_step()
        if not neutral:  # moved before the prompt: wait for neutral again
            self._neutral_since = None
            self._enter(VerifierState.WAIT_NEUTRAL, ts)
            return self._update(scores, prompt_started=False)
        if ts - self._state_since < step.prompt_delay_s:
            return self._update(scores, prompt_started=False)
        self._reset_step()
        self._prompt_ts = ts
        self._curve.append((0.0, scores[step.action]))  # curve starts at the prompt
        self._enter(VerifierState.ACTION, ts)
        return self._update(scores, prompt_started=True)

    def _on_action(self, scores: dict[ActionId, float], neutral: bool, ts: float) -> VerifierUpdate:
        """Check the requested action: order, reaction time, specificity, window, hold."""
        step, prompt_ts = self._require_step(), self._require_prompt()
        target = scores[step.action]
        since_prompt = ts - prompt_ts
        self._curve.append((since_prompt, target))
        self._peak = max(self._peak, target)

        if target < self.settings.neutral_max_activation:
            wrong = [c for c in ACTIONS[step.action].conflicts if scores[c] >= self._thresholds[c]]
            if wrong:
                return self._fail(
                    FailureReason.WRONG_ACTION, f"did {wrong[0]} instead of {step.action}", ts=ts
                )
        else:
            if self._onset_ts is None:
                self._onset_ts = ts
                if since_prompt < self.settings.challenge_min_reaction_s:
                    return self._fail(
                        FailureReason.TOO_FAST, f"reaction {since_prompt * 1000:.0f} ms", ts=ts
                    )
            conflict = max_conflict(step.action, scores)
            self._max_conflict = max(self._max_conflict, conflict)
            if conflict >= self.settings.specificity_max_conflict:
                return self._fail(FailureReason.NOT_SPECIFIC, f"conflict {conflict:.2f}", ts=ts)

        if target >= self._thresholds[step.action]:
            if self._reached_ts is None:
                if step.is_late(since_prompt):
                    return self._fail(FailureReason.TIMEOUT, "reached too late", ts=ts)
                self._reached_ts = ts
                self._first_reached_ts = self._first_reached_ts or ts
            if ts - self._reached_ts >= self.settings.action_min_hold_s:
                self._neutral_since = None
                self._enter(VerifierState.RETURN_NEUTRAL, ts)
        else:
            self._reached_ts = None  # dropped below: must reach it again
            if step.is_late(since_prompt):
                return self._fail(FailureReason.TIMEOUT, f"{step.action} not performed", ts=ts)
        return self._update(scores, prompt_started=False)

    def _on_return_neutral(
        self, scores: dict[ActionId, float], neutral: bool, ts: float
    ) -> VerifierUpdate:
        """Wait for the face to relax; then record the step and move on."""
        step, prompt_ts = self._require_step(), self._require_prompt()
        self._curve.append((ts - prompt_ts, scores[step.action]))
        if self._held_neutral(neutral, ts):
            self._finish_step(step, ts)
            if self.current_step is None:
                return self._pass(ts)
            self._enter(VerifierState.DELAY, ts)
        elif not neutral and ts - self._state_since > self.settings.neutral_timeout_s:
            return self._fail(FailureReason.NO_NEUTRAL, "face did not relax after action", ts=ts)
        return self._update(scores, prompt_started=False)

    # ---------------------------------------------------------------- helpers
    def _require_step(self) -> ChallengeStep:
        """The current step; an internal error if all steps are already done."""
        step = self.current_step
        if step is None:
            raise RuntimeError("no current step")
        return step

    def _require_prompt(self) -> float:
        """Time the current prompt was issued; an internal error if none was."""
        if self._prompt_ts is None:
            raise RuntimeError("no prompt issued for the current step")
        return self._prompt_ts

    def _held_neutral(self, neutral: bool, ts: float) -> bool:
        """Track how long the face has been neutral; True once long enough."""
        if not neutral:
            self._neutral_since = None
            return False
        if self._neutral_since is None:
            self._neutral_since = ts
        return ts - self._neutral_since >= self.settings.neutral_min_duration_s

    def _enter(self, state: VerifierState, ts: float) -> None:
        """Switch state and remember when."""
        self.state = state
        self._state_since = ts

    def _reset_step(self) -> None:
        """Clear the per-step measurements."""
        self._prompt_ts: float | None = None
        self._onset_ts: float | None = None
        self._reached_ts: float | None = None
        self._first_reached_ts: float | None = None
        self._peak = 0.0
        self._max_conflict = 0.0
        self._curve: list[tuple[float, float]] = []

    def _finish_step(self, step: ChallengeStep, ts: float) -> None:
        """Store the completed step's measurements and go to the next step."""
        prompt_ts = self._require_prompt()
        reached = self._first_reached_ts if self._first_reached_ts is not None else ts
        self._steps.append(
            StepResult(
                action=step.action,
                prompt_time=prompt_ts,
                onset_time=self._onset_ts if self._onset_ts is not None else reached,
                reached_time=reached,
                completed_time=ts,
                peak_score=self._peak,
                max_conflict=self._max_conflict,
                curve=tuple(self._curve),
            )
        )
        self.step_index += 1

    def _finish(self, passed: bool, reason: FailureReason | None, detail: str, ts: float) -> None:
        """Freeze the final result."""
        self._result = VerifierResult(
            passed=passed,
            nonce=self.challenge.nonce,
            reason=reason,
            detail=detail,
            steps=tuple(self._steps),
            identity_similarities=tuple(self._similarities),
            duration_s=ts - (self._started_at if self._started_at is not None else ts),
        )

    def _pass(self, ts: float) -> VerifierUpdate:
        """End the challenge successfully."""
        self.state = VerifierState.PASSED
        self._finish(True, None, "all steps performed", ts)
        return self._update(None, prompt_started=False)

    def _fail(self, reason: FailureReason, detail: str, *, ts: float) -> VerifierUpdate:
        """End the challenge with a failure."""
        self.state = VerifierState.FAILED
        self._finish(False, reason, detail, ts)
        return self._update(None, prompt_started=False)

    def _update(
        self, scores: dict[ActionId, float] | None, *, prompt_started: bool
    ) -> VerifierUpdate:
        """Build the per-frame update for the caller."""
        step = self.current_step
        if self.state is VerifierState.ACTION and step is not None:
            message = step.instruction
        else:
            message = MESSAGES[self.state]
        return VerifierUpdate(
            state=self.state,
            step_index=self.step_index,
            n_steps=len(self.challenge.steps),
            message=message,
            prompt_started=prompt_started,
            scores=scores,
            result=self._result,
        )
