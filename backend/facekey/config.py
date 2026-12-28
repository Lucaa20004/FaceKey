"""Central configuration for FaceKey.

Every threshold, weight and timing used by the system lives here and can be overridden
from the environment or from ``backend/.env`` using the ``FACEKEY_`` prefix, e.g.
``FACEKEY_CHALLENGE_STEP_WINDOW_S=2.0``.

Values marked "initial default" are starting points that will be tuned empirically
(see the live debug tool and the evaluation harness).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: ``backend/`` directory (parent of the ``facekey`` package).
BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """FaceKey settings, loaded from environment variables and ``backend/.env``."""

    model_config = SettingsConfigDict(
        env_prefix="FACEKEY_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # ------------------------------------------------------------------ server
    host: str = "127.0.0.1"
    """Bind address. Keep it on localhost: face data must not leave the device."""
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    debug: bool = False
    """Enables dev-only features such as the live debug overlay stream."""

    # ------------------------------------------------------------------ models
    models_dir: Path = BACKEND_DIR / "models"
    face_landmarker_filename: str = "face_landmarker.task"
    face_landmarker_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )
    insightface_model_name: str = "buffalo_l"

    # ----------------------------------------------------------- face analyzer
    face_max_faces: int = Field(2, ge=2)
    """Faces MediaPipe looks for. Must be >= 2, otherwise a second face is never seen."""
    face_min_detection_confidence: float = Field(0.5, ge=0.0, le=1.0)
    face_min_presence_confidence: float = Field(0.5, ge=0.0, le=1.0)
    face_min_tracking_confidence: float = Field(0.5, ge=0.0, le=1.0)

    # ----------------------------------------------------------------- storage
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'facekey.db').as_posix()}"
    encryption_key: SecretStr | None = None
    """Fernet key for template encryption. Without it the API refuses to store anything."""

    # --------------------------------------------------------------------- PIN
    pin_min_length: int = Field(6, ge=4, le=12)
    """Min digits of a new PIN."""
    pin_hash_log2_n: int = Field(15, ge=10, le=20)
    """scrypt cost of PIN hashes (N = 2^this); higher = slower to guess."""

    # ------------------------------------------------------------- web sockets
    ws_start_timeout_s: float = Field(10.0, gt=0)
    """Max time for the client to send its first message."""
    ws_idle_timeout_s: float = Field(5.0, gt=0)
    """Max wait for the next frame before the connection is closed."""
    ws_max_frame_bytes: int = Field(1_000_000, gt=0)
    """Largest accepted JPEG file (a 640x480 frame is about 50 kB)."""
    ws_max_frame_pixels: int = Field(1920 * 1080, gt=0)
    """Largest accepted image; checked before decoding."""

    # ------------------------------------------------- protected actions (demo bank)
    approval_ttl_s: float = Field(60.0, gt=0)
    """How long a successful authentication can be used to confirm its action."""
    transfer_ttl_s: float = Field(300.0, gt=0)
    """How long a prepared demo transfer waits for confirmation."""

    # ---------------------------------------------------------------- identity
    identity_threshold: float = Field(0.45, ge=-1.0, le=1.0)
    """Min cosine similarity to the enrolled template (initial default)."""
    identity_full_similarity: float = Field(0.7, ge=-1.0, le=1.0)
    """Similarity that earns the full identity score in the fusion (initial default)."""
    identity_check_every_n_frames: int = Field(5, ge=1)
    """Re-check identity and single-face constraint every N frames."""
    identity_det_size: int = Field(640, ge=160, le=1280, multiple_of=32)
    """Input size (pixels, square) of InsightFace's face detector."""
    identity_det_threshold: float = Field(0.5, gt=0.0, lt=1.0)
    """Min confidence for InsightFace to accept a detected face."""

    # -------------------------------------------------------------- enrollment
    enrollment_identity_frames: int = Field(20, ge=1)
    enrollment_reps_per_action: int = Field(5, ge=2)
    activation_threshold_fraction: float = Field(0.5, gt=0.0, le=1.0)
    """Per-user action threshold = fraction × user's mean enrolled peak."""
    activation_threshold_min: float = Field(0.3, ge=0.0, le=1.0)
    """Absolute lower bound for any per-user action threshold (initial default)."""
    enrollment_identity_timeout_s: float = Field(60.0, gt=0)
    """Max time to capture the neutral identity frames."""
    enrollment_rep_timeout_s: float = Field(15.0, gt=0)
    """Max time for one repetition of an action before it has to be repeated."""
    enrollment_max_failed_reps: int = Field(5, ge=1)
    """Failed repetitions in a row (same action) that end the enrollment."""

    # --------------------------------------------------------------- signature
    signature_curve_points: int = Field(32, ge=8)
    """Points each action curve is resampled to."""
    signature_dtw_band: float = Field(0.2, gt=0.0, le=1.0)
    """Max DTW time shift, as a fraction of the curve length (Sakoe-Chiba band)."""
    signature_duration_weight: float = Field(0.1, ge=0.0)
    """Weight of |ln(duration ratio)| in the curve distance (initial default)."""
    signature_threshold_std: float = Field(2.0, ge=0.0)
    """Signature threshold = mean + this × std of the leave-one-out distances."""
    signature_threshold_min: float = Field(0.05, gt=0.0)
    signature_threshold_max: float = Field(0.2, gt=0.0)
    """Limits of the per-user signature threshold (initial defaults)."""

    # --------------------------------------------------------------- challenge
    challenge_length: int = Field(3, ge=1, le=6)
    """Number of distinct actions per challenge (3 of 6 → 120 sequences)."""
    challenge_expiry_s: float = Field(30.0, gt=0)
    challenge_step_window_s: float | None = Field(None, gt=0)
    """Time allowed to reach the action threshold after the prompt is shown.

    TEMPORARILY DISABLED (``None`` = no per-step time limit) while the action scores
    are being tuned: 1.5 s felt too short in live testing. The overall
    ``challenge_expiry_s`` still ends every challenge. A per-step limit is part of the
    security design (it limits how long an attacker has to respond to a prompt), so
    set this again (e.g. ``FACEKEY_CHALLENGE_STEP_WINDOW_S=2.5``) before evaluation.
    See TODO.md.
    """
    challenge_min_reaction_s: float = Field(0.15, ge=0)
    """Reactions faster than this are physiologically implausible → fail."""
    challenge_prompt_delay_min_s: float = Field(0.3, ge=0)
    challenge_prompt_delay_max_s: float = Field(1.0, ge=0)
    """A random delay in [min, max] is inserted before each prompt."""
    neutral_max_activation: float = Field(0.2, ge=0.0, le=1.0)
    """All action scores must be below this to count as 'neutral' (initial default)."""
    specificity_max_conflict: float = Field(0.4, ge=0.0, le=1.0)
    """Conflicting actions must stay below this during a step (initial default)."""
    challenge_nonce_bytes: int = Field(32, ge=16)
    """Random bytes in each challenge nonce (32 bytes ≈ 10^77 possibilities)."""
    neutral_min_duration_s: float = Field(0.2, ge=0)
    """How long the face must stay neutral before a prompt (and after an action)."""
    neutral_timeout_s: float = Field(3.0, gt=0)
    """Max time to reach (or return to) a neutral face before the challenge fails."""
    action_min_hold_s: float = Field(0.1, ge=0)
    """The action must stay above its threshold this long (filters one-frame spikes)."""
    face_lost_max_s: float = Field(0.5, gt=0)
    """Max continuous time with no face visible before the challenge fails."""
    identity_max_gap_s: float = Field(1.0, gt=0)
    """Max time between two identity checks (embeddings) before the challenge fails."""
    max_frame_gap_s: float = Field(0.5, gt=0)
    """Max time between two frames; larger gaps (stalled/throttled stream) fail."""

    # ------------------------------------------------------------------ fusion
    fusion_weight_identity: float = Field(0.6, ge=0.0, le=1.0)
    fusion_weight_signature: float = Field(0.4, ge=0.0, le=1.0)
    fusion_threshold: float = Field(0.7, ge=0.0, le=1.0)
    """Min fused score once the challenge gate has passed (initial default)."""

    # --------------------------------------------------------------- lockout
    max_failed_attempts: int = Field(5, ge=1)
    lockout_duration_s: float = Field(300.0, ge=0)

    # ------------------------------------------- research (evaluation only, never product)
    research_data_dir: Path = BACKEND_DIR / "data"
    """Where the separate research mode keeps recordings made with consent (gitignored)."""
    research_prompt_tolerance_s: float = Field(0.15, ge=0)
    """A replayed prompt may differ this much from the recorded one, else it is excluded."""
    research_calibration_reps: int = Field(3, ge=1)
    """How often each action is performed in a calibration recording."""
    research_calibration_relax_s: float = Field(2.5, gt=1.0)
    research_calibration_hold_s: float = Field(2.0, gt=0.5)
    """Fixed clock of a calibration: relax, then perform the action."""
    research_min_fps: float = Field(10.0, gt=0)
    research_min_brightness: float = Field(60.0, ge=0, le=255)
    research_min_face_height: float = Field(0.25, ge=0, le=1)
    """Quality warnings after a recording (face height as a share of the picture)."""

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        """Reject combinations of values that contradict each other."""
        if self.challenge_prompt_delay_min_s > self.challenge_prompt_delay_max_s:
            raise ValueError("challenge_prompt_delay_min_s must be <= challenge_prompt_delay_max_s")
        window = self.challenge_step_window_s
        if window is not None and self.challenge_min_reaction_s >= window:
            raise ValueError("challenge_min_reaction_s must be < challenge_step_window_s")
        if self.activation_threshold_min <= self.neutral_max_activation:
            raise ValueError("activation_threshold_min must be > neutral_max_activation")
        if self.identity_full_similarity <= self.identity_threshold:
            raise ValueError("identity_full_similarity must be > identity_threshold")
        if self.signature_threshold_min > self.signature_threshold_max:
            raise ValueError("signature_threshold_min must be <= signature_threshold_max")
        if abs(self.fusion_weight_identity + self.fusion_weight_signature - 1.0) > 1e-6:
            raise ValueError("fusion weights must sum to 1.0")
        return self

    @property
    def face_landmarker_path(self) -> Path:
        """Absolute path of the MediaPipe Face Landmarker model file."""
        return self.models_dir / self.face_landmarker_filename

    @property
    def insightface_model_dir(self) -> Path:
        """Folder where InsightFace unpacks its model pack (``<models_dir>/models/<name>``)."""
        return self.models_dir / "models" / self.insightface_model_name


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
