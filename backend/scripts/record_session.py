"""RESEARCH MODE: records consenting participants for the evaluation (Phase 7).

This is the only program in FaceKey that saves camera images. It is not part of the
product and refuses to record anybody without consent on file. Recordings stay in memory
until somebody confirms that they may be kept.

Usage (from ``backend/``); docs/STUDY_PROTOCOL.md explains the study::

    uv run python scripts/record_session.py session T01 --tuning    # tuning group
    uv run python scripts/record_session.py session P01             # test group
    uv run python scripts/record_session.py status                  # what is missing

``session`` guides through everything and continues where it was stopped. Attacks,
impostors and single recordings::

    uv run python scripts/record_session.py attack P02 --claims P01 --type printed_photo
    uv run python scripts/record_session.py impostor P02 --claims P01
    uv run python scripts/record_session.py genuine P01 --condition light=dim
    uv run python scripts/record_session.py enroll P01 --actions SMILE FROWN OPEN_MOUTH
    uv run python scripts/record_session.py calibrate T01
    uv run python scripts/record_session.py sus P01

Deleting::

    uv run python scripts/record_session.py delete P01              # withdraw consent
    uv run python scripts/record_session.py delete-attacks deepfake

In the camera window: ``q``/``Esc`` stops and discards the recording.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

# Allow running as a plain script from backend/ without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facekey.api.errors import StreamError  # noqa: E402
from facekey.api.frames import CameraFrameProcessor, SharedEmbedder, decode_jpeg  # noqa: E402
from facekey.config import Settings, get_settings  # noqa: E402
from facekey.core.actions import ActionId  # noqa: E402
from facekey.core.challenge import NotEnoughActionsError  # noqa: E402
from research.consent import (  # noqa: E402
    ATTACKS_QUESTION,
    CONSENT_TEXT,
    CONSENT_VERSION,
    DEEPFAKE_QUESTION,
    SUS_QUESTIONS,
)
from research.dataset import (  # noqa: E402
    AttackType,
    Consent,
    ConsentError,
    Dataset,
    Kind,
    Label,
    Participant,
    Role,
    Session,
)
from research.plan import GENUINE_PLAN, check_conditions, overview, progress  # noqa: E402
from research.quality import image_problems, replay_problems, timing_problems  # noqa: E402
from research.recorder import (  # noqa: E402
    CalibrationDriver,
    ChallengeDriver,
    Driver,
    EnrollmentDriver,
    Recorder,
)
from research.replay import extract, save_features  # noqa: E402
from scripts.live_debug import (  # noqa: E402
    draw_challenge_overlay,
    draw_enrollment_overlay,
    open_camera,
)

WINDOW = "FaceKey RESEARCH RECORDING (q = stop and discard)"
#: Same frame rate and image quality as the web page.
FPS = 15
JPEG_QUALITY = 85

Ask = Callable[[str], str]


def key_values(pairs: list[str]) -> dict[str, str]:
    """Parse ``["light=dim"]`` into a dictionary."""
    result = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not (key.strip() and separator and value.strip()):
            raise SystemExit(f"Expected key=value, got {pair!r}")
        result[key.strip()] = value.strip()
    return result


def yes(ask: Ask, question: str) -> bool:
    """Ask a yes/no question; anything but a clear yes means no."""
    return ask(f"{question} [y/N] ").strip().lower() in ("y", "yes")


# ------------------------------------------------------- consent and questions
def record_consent(
    dataset: Dataset,
    code: str,
    groups: dict[str, str],
    ask: Ask = input,
    role: Role = Role.TEST,
) -> bool:
    """Show the consent text and store the answer; returns whether the person agreed."""
    if code in dataset.participants():
        raise SystemExit(f"{code} already exists. Delete it first, or use another code.")
    print(CONSENT_TEXT)
    if ask('Type "I AGREE" to take part: ').strip().upper() != "I AGREE":
        print("Nothing was saved.")
        return False
    consent = Consent(
        version=CONSENT_VERSION,
        given_at=datetime.now(UTC).isoformat(),
        attacks=yes(ask, ATTACKS_QUESTION),
        deepfake=yes(ask, DEEPFAKE_QUESTION),
    )
    dataset.save_participant(Participant(id=code, consent=consent, groups=groups, role=role))
    print(f"Consent saved for {code}.")
    return True


def ask_sus(dataset: Dataset, code: str, ask: Ask = input) -> None:
    """Ask the ten usability questions."""
    participant = dataset.participant(code)
    print("Answer from 1 (strongly disagree) to 5 (strongly agree).")
    answers = []
    for i, question in enumerate(SUS_QUESTIONS, 1):
        answer = ""
        while answer not in ("1", "2", "3", "4", "5"):
            answer = ask(f"{i}. {question} ").strip()
        answers.append(int(answer))
    dataset.save_participant(participant.model_copy(update={"sus": answers}))
    print("Thank you.")


# ------------------------------------------------------------------- recording
def claimed_thresholds(dataset: Dataset, code: str) -> Mapping[ActionId, float]:
    """Calibrated thresholds from the claimed person's latest successful enrollment."""
    for session in reversed(dataset.sessions()):
        if session.kind is Kind.ENROLL and session.claimed_id == code and session.thresholds:
            return session.thresholds
    raise SystemExit(f"{code} has no successful enrollment yet. Record one first.")


def encode(frame: np.ndarray) -> bytes:
    """JPEG like the web page sends it."""
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("could not encode the frame")
    return data.tobytes()


def draw(frame: np.ndarray, recorder: Recorder) -> np.ndarray:
    """The mirrored picture with the current instruction and a recording sign."""
    view = cv2.flip(frame, 1)
    driver = recorder.driver
    if isinstance(driver, ChallengeDriver):
        draw_challenge_overlay(view, view.shape[1], driver)
    elif driver.update is not None:
        draw_enrollment_overlay(view, view.shape[1], driver.update)
    cv2.circle(view, (view.shape[1] - 24, view.shape[0] - 24), 8, (60, 60, 230), -1)
    return view


def film(recorder: Recorder, camera: int) -> bool:
    """Record until the session has ended; returns False if it was stopped."""
    cap = open_camera(camera, 640, 480)
    last = float("-inf")
    try:
        while not recorder.finished:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera stopped delivering frames")
            now = time.monotonic()
            if now - last >= 0.9 / FPS:
                last = now
                recorder.add(encode(frame), now)
            cv2.imshow(WINDOW, draw(frame, recorder))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                return False
        cv2.waitKey(1500)  # leave the outcome on screen for a moment
        return True
    finally:
        cap.release()
        cv2.destroyAllWindows()


class Station:
    """The recording computer: models are loaded once and used for everybody."""

    def __init__(self, dataset: Dataset, settings: Settings, camera: int, ask: Ask = input) -> None:
        """Load the models."""
        self.dataset = dataset
        self.settings = settings
        self._camera = camera
        self._ask = ask
        self._embedder = SharedEmbedder(settings)
        print("Loading the models...")
        self._processor().close()

    def _processor(self) -> CameraFrameProcessor:
        """A new processor: each video needs its own, because it tracks the face."""
        return CameraFrameProcessor(self.settings, self._embedder)

    def _check(self, session: Session, frames: list[bytes]) -> tuple[list, list[str]]:
        """Analyze the recording like the evaluation will; returns (features, problems)."""
        processor = self._processor()
        try:
            features = extract(session, frames, processor, self.settings)
        finally:
            processor.close()
        middle = [frames[len(frames) * k // 4] for k in (1, 2, 3)]
        images = [decode_jpeg(f, self.settings) for f in middle]
        faces = [self._embedder.embed_all(i) for i in images]
        thresholds = (
            claimed_thresholds(self.dataset, session.claimed_id)
            if session.kind is Kind.AUTH
            else {}
        )
        return features, [
            *timing_problems(session.timestamps, self.settings),
            *image_problems(images, faces, session.conditions, self.settings),
            *replay_problems(session, features, self.settings, thresholds),
        ]

    def record(
        self,
        driver: Driver,
        participant: str,
        claimed: str | None = None,
        label: Label | None = None,
        attack: AttackType | None = None,
        conditions: Mapping[str, str] | None = None,
    ) -> Session | None:
        """Film, check and save one session; ``None`` if it was stopped or discarded."""
        self.dataset.require_consent(participant, claimed or participant, attack)
        processor = self._processor()
        recorder = Recorder(driver, processor, self.settings)
        try:
            completed = film(recorder, self._camera)
        finally:
            processor.close()
        if not completed:
            self._discarded(participant)
            return None
        session = recorder.session(participant, claimed, label, attack, conditions)
        print("Checking the recording...")
        features, problems = self._check(session, recorder.frames)
        for problem in problems:
            print(f"  WARNING: {problem}")
        answer = ""
        while answer not in ("k", "d"):
            answer = self._ask("k = keep, d = discard: ").strip().lower()
        if answer == "d":
            self._discarded(participant)
            return None
        self.dataset.save_session(session, recorder.frames)
        save_features(self.dataset, session, features, self.settings)
        print("Saved.")
        return session

    def _discarded(self, participant: str) -> None:
        """Count recordings that were not kept, so that the report can mention them."""
        person = self.dataset.participant(participant)
        update = {"discarded": person.discarded + 1}
        self.dataset.save_participant(person.model_copy(update=update))
        print("Discarded. No image was saved.")


# -------------------------------------------------------------- guided session
def ready(ask: Ask, text: str) -> bool:
    """Wait until the participant is ready; ``s`` stops the session."""
    return ask(f"\n{text}\nEnter = start, s = stop for now: ").strip().lower() != "s"


def guided_enrollment(station: Station, code: str, ask: Ask) -> bool:
    """Enroll, leaving out actions that do not work; returns False if stopped."""
    actions = list(ActionId)
    while ready(ask, "ENROLLMENT: follow the instructions, relax your face after each one."):
        driver = EnrollmentDriver(actions, station.settings)
        session = station.record(driver, code)
        if session is not None and session.thresholds:
            return True
        failed = driver.update.action if driver.update and driver.update.finished else None
        if failed is None:
            continue
        if len(actions) <= station.settings.challenge_length:
            print("Too few actions are left for the face check. This person cannot take part.")
            return False
        if yes(ask, f"{failed} did not work. Leave it out?"):
            actions.remove(failed)
    return False


def guided_session(station: Station, code: str, ask: Ask = input) -> bool:
    """Everything a participant has to do, starting with what is missing.

    Returns True when nothing is left to do in this session (attacks are recorded later,
    by the team).
    """
    dataset, settings = station.dataset, station.settings
    person = dataset.participant(code)
    if person.role is Role.TUNING:
        while not progress(person, dataset.sessions()).calibrated:
            text = "CALIBRATION: do what is shown until it changes, then relax your face."
            if not ready(ask, text):
                return False
            station.record(CalibrationDriver(settings), code)
        print(f"{code} is complete. Thank you!")
        return True

    if not progress(person, dataset.sessions()).enrolled and not guided_enrollment(
        station, code, ask
    ):
        return False
    while True:
        state = progress(person, dataset.sessions())
        i = state.next_block
        if i is None:
            break
        block, n = GENUINE_PLAN[i], state.genuine[i] + 1
        if not ready(ask, f"ATTEMPT {n} of {block.count}: {block.instruction}"):
            return False
        driver = ChallengeDriver(claimed_thresholds(dataset, code), settings)
        station.record(driver, code, label=Label.GENUINE, conditions=block.conditions)
    if dataset.participant(code).sus is None:
        ask_sus(dataset, code, ask)
    print(f"{code} is complete. Thank you!")
    return True


def record(args: argparse.Namespace, dataset: Dataset, settings: Settings) -> int:
    """Record one single session."""
    code = args.participant
    claimed = getattr(args, "claims", None) or code
    attack = AttackType(args.type) if args.command == "attack" else None
    if args.command == "impostor" and claimed == code:
        raise SystemExit("An impostor must claim to be somebody else.")
    dataset.require_consent(code, claimed, attack)
    conditions = key_values(args.condition)
    check_conditions(conditions)
    label = None
    driver: Driver
    if args.command == "calibrate":
        if dataset.participant(code).role is not Role.TUNING:
            raise SystemExit(f"{code} belongs to the test group. Tuning needs other people.")
        driver = CalibrationDriver(settings)
    elif args.command == "enroll":
        driver = EnrollmentDriver(args.actions or list(ActionId), settings)
    else:
        driver = ChallengeDriver(claimed_thresholds(dataset, claimed), settings)
        label = Label(args.command)
    station = Station(dataset, settings, args.camera)
    return 0 if station.record(driver, code, claimed, label, attack, conditions) else 1


def session_command(args: argparse.Namespace, dataset: Dataset, settings: Settings) -> int:
    """Consent if needed, then the guided session."""
    role = Role.TUNING if args.tuning else Role.TEST
    known = dataset.participants().get(args.participant)
    if known is None:
        if not record_consent(dataset, args.participant, key_values(args.group), role=role):
            return 1
    elif args.tuning and known.role is not Role.TUNING:
        raise SystemExit(f"{known.id} already belongs to the test group.")
    if not guided_session(Station(dataset, settings, args.camera), args.participant):
        print("Stopped. Run the same command to continue.")
        return 1
    return 0


# ---------------------------------------------------------------- command line
def build_parser() -> argparse.ArgumentParser:
    """Describe the commands."""
    parser = argparse.ArgumentParser(description="FaceKey research recordings (with consent)")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, text in (
        ("session", "guide a participant through everything"),
        ("consent", "only add a participant"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("participant", help="a code such as P01, never a name")
        command.add_argument("--group", action="append", default=[], metavar="KEY=VALUE")
        command.add_argument("--tuning", action="store_true", help="tuning group, not results")
        command.add_argument("--camera", type=int, default=0)

    for name in ("calibrate", "enroll", "genuine", "impostor", "attack"):
        command = commands.add_parser(name, help=f"record: {name}")
        command.add_argument("participant", help="who is in front of the camera")
        command.add_argument("--condition", action="append", default=[], metavar="KEY=VALUE")
        command.add_argument("--camera", type=int, default=0)
        if name in ("impostor", "attack"):
            command.add_argument("--claims", required=True, help="the enrolled person claimed")
        if name == "attack":
            command.add_argument("--type", required=True, choices=[t.value for t in AttackType])
        if name == "enroll":
            choices = [a.value for a in ActionId]
            command.add_argument("--actions", nargs="+", choices=choices, help="default: all six")

    commands.add_parser("sus", help="usability questionnaire").add_argument("participant")
    commands.add_parser("status", help="what is still missing")
    delete = commands.add_parser("delete", help="withdraw consent: delete everything of a person")
    delete.add_argument("participant")
    attacks = commands.add_parser("delete-attacks", help="delete all recordings of an attack type")
    attacks.add_argument("type", choices=[t.value for t in AttackType])
    return parser


def run(args: argparse.Namespace, dataset: Dataset, settings: Settings) -> int:
    """Execute one command."""
    if args.command == "consent":
        role = Role.TUNING if args.tuning else Role.TEST
        groups = key_values(args.group)
        return 0 if record_consent(dataset, args.participant, groups, role=role) else 1
    if args.command == "session":
        return session_command(args, dataset, settings)
    if args.command == "sus":
        ask_sus(dataset, args.participant)
    elif args.command == "status":
        print(overview(dataset))
    elif args.command == "delete":
        dataset.participant(args.participant)
        if not yes(input, f"Delete {args.participant} and ALL recordings involving them?"):
            return 1
        print(
            f"Deleted {args.participant} and {dataset.delete_participant(args.participant)} "
            "sessions. Delete old folders in reports/ and evaluate again."
        )
    elif args.command == "delete-attacks":
        if not yes(input, f"Delete ALL recordings of type {args.type}?"):
            return 1
        print(f"Deleted {dataset.delete_attacks(AttackType(args.type))} sessions.")
    else:
        return record(args, dataset, settings)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line; expected problems end with a message, not a traceback."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    try:
        return run(args, Dataset(settings.research_data_dir), settings)
    except (ConsentError, StreamError, NotEnoughActionsError) as error:
        raise SystemExit(f"Not possible: {error}") from None
    except ValueError as error:
        raise SystemExit(f"Invalid input: {error}") from None


if __name__ == "__main__":
    raise SystemExit(main())
