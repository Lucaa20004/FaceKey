"""API tests: REST, enrollment and authentication over real WebSockets, lockout.

The camera is replaced by simulated people: a "frame" is the JSON form of what the face
analysis would have found, and :class:`FakeProcessor` decodes it. Client and server work
in lock step (one frame, one answer) on a fake clock, so the tests are repeatable.
"""

import dataclasses
import itertools
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from facekey.api.errors import StreamError
from facekey.api.frames import CameraFrameProcessor, SharedEmbedder, decode_jpeg, jpeg_size
from facekey.api.main import create_app
from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.frame_features import FrameFeatures
from facekey.core.identity import FaceEmbedder
from facekey.storage.repository import Repository
from tests.synthetic import OTHER, Person, StyledPerson, neutral, pose

PIN = "271828"
PIN_HEADER = {"X-FaceKey-PIN": PIN}
THREE = ["SMILE", "FROWN", "OPEN_MOUTH"]
FPS = 15.0
REAL_SETTINGS = Settings(_env_file=None)
INSTRUCTION_TO_ACTION = {
    "Smile": "SMILE",
    "Frown": "FROWN",
    "Open your mouth": "OPEN_MOUTH",
}


class FakeProcessor:
    """Reads the features directly from the 'frame'."""

    def process(self, data: bytes, timestamp: float, *, embed: bool) -> FrameFeatures:
        """Decode one simulated frame; the embedding is only visible when requested."""
        frame = json.loads(data)
        n = frame["n_faces"]
        embedding = np.array(frame["embedding"]) if embed and n else None
        return FrameFeatures(timestamp, n, frame["blendshapes"], embedding, n if embed else None)

    def close(self) -> None:
        """Nothing to release."""


@dataclass
class Server:
    """A test server with its settings."""

    client: TestClient
    settings: Settings

    @property
    def repository(self) -> Repository:
        """The server's database."""
        return self.client.app.state.runtime.repository

    def create_user(self, username: str = "ana", **body: object):
        """``POST /api/users`` with defaults."""
        defaults = {"username": username, "pin": PIN, "enabled_actions": THREE}
        return self.client.post("/api/users", json=defaults | body)


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Settings for a temporary server."""
    values = {
        "models_dir": tmp_path,
        "database_url": f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
        "encryption_key": SecretStr(Fernet.generate_key().decode()),
        "pin_hash_log2_n": 10,
    }
    return Settings(**(values | overrides))


def make_server(settings: Settings) -> Server:
    """A server whose clock advances by one frame whenever it is read."""
    ticks = itertools.count()
    app = create_app(
        settings, processor_factory=FakeProcessor, clock=lambda: 100.0 + next(ticks) / FPS
    )
    return Server(TestClient(app), settings)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    """A fresh server with an empty database."""
    instance = make_server(make_settings(tmp_path))
    with instance.client:
        yield instance


@pytest.fixture
def enrolled(server: Server) -> Server:
    """A server where 'ana' has enrolled in the default style."""
    assert server.create_user().status_code == 201
    assert run_enroll(server, StyledPerson(seed=1))[-1]["success"]
    return server


@dataclass
class Camera:
    """Turns a simulated person into frames, following the server's prompts."""

    person: Person
    index: int = 0
    prompt_t: float | None = None
    action: str | None = None
    messages: list[dict] = field(default_factory=list)

    def frame(self) -> bytes:
        """The next frame."""
        t = 100.0 + self.index / FPS
        self.index += 1
        n = self.person.n_faces_at(t)
        blendshapes = self.person.blendshapes(t, self.prompt_t, self.action) if n else {}
        embedding = [float(v) for v in self.person.embedding_at(t)]
        return json.dumps(
            {"n_faces": n, "blendshapes": blendshapes, "embedding": embedding}
        ).encode()

    def see(self, message: dict) -> None:
        """React to a server message: a prompt starts the action shown as text."""
        self.messages.append(message)
        if message.get("prompt_started"):
            self.prompt_t = 100.0 + self.index / FPS
            self.action = INSTRUCTION_TO_ACTION[message["message"]]


def run_stream(server: Server, path: str, start: dict, person: Person, stop=None) -> list[dict]:
    """Play a whole session; returns all server messages.

    ``stop(message)`` may return True to disconnect early.
    """
    camera = Camera(person)
    with server.client.websocket_connect(path) as ws:
        ws.send_json({"type": "start"} | start)
        camera.see(ws.receive_json())
        while camera.messages[-1]["type"] in ("ready", "status"):
            if stop is not None and stop(camera.messages[-1]):
                break
            ws.send_bytes(camera.frame())
            camera.see(ws.receive_json())
    return camera.messages


def run_enroll(server: Server, person: Person, **start: object) -> list[dict]:
    """Enroll 'ana' with the right PIN."""
    return run_stream(server, "/ws/enroll", {"username": "ana", "pin": PIN} | start, person)


def run_auth(server: Server, person: Person, username: str = "ana", stop=None) -> list[dict]:
    """Authenticate by face."""
    return run_stream(server, "/ws/auth", {"username": username}, person, stop)


# ===================================================================== REST
def test_list_actions(server: Server) -> None:
    """All six actions with their instructions."""
    body = server.client.get("/api/actions").json()
    assert [a["id"] for a in body] == [a.value for a in ActionId]
    assert body[0]["instruction"] == "Smile"


def test_create_and_read_user(server: Server) -> None:
    """A new account shows its actions and is not enrolled; the PIN is never returned."""
    response = server.create_user("Ana")
    assert response.status_code == 201
    expected = {
        "username": "ana",
        "enabled_actions": THREE,
        "enrolled": False,
        "can_use_face": True,
    }
    assert response.json() == expected
    assert server.client.get("/api/users/ANA").json() == expected
    assert server.client.get("/api/users/bob").status_code == 404
    assert server.create_user("ana").json()["code"] == "USERNAME_TAKEN"


def test_user_with_too_few_actions_is_pin_only(server: Server) -> None:
    """Accessibility: the account works, but only with the PIN."""
    assert server.create_user(enabled_actions=["SMILE"]).json()["can_use_face"] is False
    assert run_enroll(server, StyledPerson())[-1]["code"] == "NOT_ENOUGH_ACTIONS"
    response = server.client.post("/api/auth/pin", json={"username": "ana", "pin": PIN})
    assert response.json() == {"accepted": True}


@pytest.mark.parametrize(
    "body",
    [
        {"username": "a"},
        {"username": "../etc"},
        {"pin": "12345"},
        {"pin": "abcdef"},
        {"enabled_actions": ["HAPPY"]},
    ],
)
def test_invalid_users_rejected(server: Server, body: dict) -> None:
    """Bad names, short or non-numeric PINs and unknown actions."""
    assert server.create_user(**({"username": "ana"} | body)).status_code == 422


def test_invalid_input_names_the_field_but_never_repeats_the_pin(server: Server) -> None:
    """Every error has the same form, and a mistyped PIN is not echoed."""
    short = server.create_user(pin="12345").json()
    assert (short["code"], short["field"]) == ("INVALID_INPUT", "pin")
    assert str(server.settings.pin_min_length) in short["message"]
    response = server.create_user(pin="secret77")
    assert response.json()["field"] == "pin" and "secret77" not in response.text
    assert server.create_user("a").json()["field"] == "username"
    broken = server.client.post("/api/users", content="{", headers={"Content-Type": "text/json"})
    assert broken.status_code == 422 and broken.json()["code"] == "INVALID_INPUT"


def test_public_config_has_no_thresholds(server: Server) -> None:
    """The web page learns only what it needs."""
    assert server.client.get("/api/config").json() == {
        "pin_min_length": 6,
        "challenge_length": 3,
        "debug": False,
    }


def test_pin_lockout_over_rest(server: Server) -> None:
    """Wrong PINs give 401, then 429 with Retry-After, even for the right PIN."""
    server.create_user()
    for _ in range(server.settings.max_failed_attempts):
        wrong = server.client.post("/api/auth/pin", json={"username": "ana", "pin": "000000"})
        assert wrong.status_code == 401
    locked = server.client.post("/api/auth/pin", json={"username": "ana", "pin": PIN})
    assert locked.status_code == 429 and locked.json()["code"] == "LOCKED"
    assert int(locked.headers["Retry-After"]) > 0
    assert server.client.delete("/api/users/ana", headers=PIN_HEADER).status_code == 429


def test_delete_needs_pin_and_removes_data(enrolled: Server) -> None:
    """Only the owner can delete; afterwards nothing is left."""
    user_id = enrolled.repository.get_user("ana").id
    assert enrolled.client.delete("/api/users/ana").status_code == 401
    wrong = {"X-FaceKey-PIN": "000000"}
    assert enrolled.client.delete("/api/users/ana", headers=wrong).status_code == 401
    assert enrolled.client.delete("/api/users/ana", headers=PIN_HEADER).status_code == 204
    assert enrolled.client.get("/api/users/ana").status_code == 404
    assert enrolled.repository.load_enrollment(user_id) is None
    assert enrolled.repository.attempts(user_id) == []


def test_missing_key_disables_storage_but_not_health(tmp_path: Path) -> None:
    """Without a key nothing is stored unencrypted: clear error instead."""
    server = make_server(make_settings(tmp_path, encryption_key=None))
    assert server.client.get("/health").status_code == 200
    response = server.create_user()
    assert response.status_code == 503 and response.json()["code"] == "NO_ENCRYPTION_KEY"
    assert not (tmp_path / "api.db").exists()
    assert run_auth(server, Person())[-1]["code"] == "NO_ENCRYPTION_KEY"


# =============================================================== enrollment
def test_enrollment_stores_profiles(enrolled: Server) -> None:
    """After a guided enrollment the user is enrolled with the chosen actions."""
    info = enrolled.client.get("/api/users/ana").json()
    assert info["enrolled"] is True and info["enabled_actions"] == THREE
    stored = enrolled.repository.load_enrollment(enrolled.repository.get_user("ana").id)
    assert stored is not None and set(stored.profiles) == {ActionId(a) for a in THREE}


@pytest.mark.parametrize("start", [{"pin": "000000"}, {"pin": None}, {"username": "bob"}])
def test_enrollment_needs_the_pin(server: Server, start: dict) -> None:
    """Without the PIN nobody can replace a user's face; unknown names look the same."""
    server.create_user()
    messages = run_enroll(server, StyledPerson(), **start)
    assert [m["type"] for m in messages] == ["error"]
    assert messages[0]["code"] == "WRONG_PIN"


def test_failed_enrollment_stores_nothing_and_names_the_action(server: Server) -> None:
    """The user learns which action to disable and can then enroll without it."""
    server.create_user(enabled_actions=[*THREE, "RAISE_EYEBROWS"])
    frozen_brows = StyledPerson(perform=lambda a: neutral() if a == "FROWN" else pose(a))
    last = run_enroll(server, frozen_brows, actions=THREE)[-1]
    assert last["success"] is False
    assert (last["failure"], last["action"]) == ("TOO_MANY_RETRIES", "FROWN")
    info = server.client.get("/api/users/ana").json()
    assert info["enrolled"] is False and len(info["enabled_actions"]) == 4


def test_interrupted_re_enrollment_keeps_old_data(enrolled: Server) -> None:
    """Leaving halfway does not touch the existing enrollment."""
    start = {"username": "ana", "pin": PIN}
    someone = StyledPerson(embedding_at=lambda t: OTHER)
    run_stream(enrolled, "/ws/enroll", start, someone, stop=lambda m: m.get("prompt_started"))
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["accepted"] is True


# =========================================================== authentication
def test_enrolled_user_is_accepted_and_logged(enrolled: Server) -> None:
    """Full flow: the attempt is logged with scores and timings."""
    messages = run_auth(enrolled, StyledPerson(seed=2))
    assert messages[0]["type"] == "ready" and messages[0]["steps"] == 3
    assert messages[-1]["accepted"] is True and messages[-1]["locked_for_s"] == 0
    attempt = enrolled.repository.attempts(enrolled.repository.get_user("ana").id)[-1]
    assert attempt.accepted and attempt.method == "FACE"
    assert attempt.fused_score is not None
    assert attempt.fused_score >= enrolled.settings.fusion_threshold
    steps = json.loads(attempt.steps)
    assert {s["action"] for s in steps} == set(THREE)
    assert all(s["reaction_time_s"] > 0 and s["signature_score"] > 0 for s in steps)


def test_client_learns_neither_challenge_nor_scores(enrolled: Server) -> None:
    """Before the first prompt no action is named, and no scores are ever sent."""
    messages = run_auth(enrolled, StyledPerson(seed=2))
    first_prompt = next(i for i, m in enumerate(messages) if m.get("prompt_started"))
    before = json.dumps(messages[:first_prompt])
    assert not any(text in before for text in (*THREE, *INSTRUCTION_TO_ACTION))
    assert "score" not in json.dumps(messages)


def test_debug_mode_sends_scores(tmp_path: Path) -> None:
    """The dev overlay gets live scores, only when debug is on."""
    server = make_server(make_settings(tmp_path, debug=True))
    server.create_user()
    enrollment = run_enroll(server, StyledPerson(seed=1))
    assert enrollment[-1]["success"] and any(m.get("scores") for m in enrollment)
    messages = run_auth(server, StyledPerson(seed=2))
    assert any(m.get("scores") for m in messages)
    assert messages[-1]["debug"]["fused_score"] > 0


@pytest.mark.parametrize(
    ("person", "failure"),
    [
        (StyledPerson(embedding_at=lambda t: OTHER), "IDENTITY_MISMATCH"),
        (StyledPerson(face_at=lambda t: neutral()), "EXPIRED"),
        (StyledPerson(n_faces_at=lambda t: 2), "MULTIPLE_FACES"),
    ],
)
def test_attacks_are_denied(enrolled: Server, person: Person, failure: str) -> None:
    """Another person, a photo and a second face are denied and logged."""
    last = run_auth(enrolled, person)[-1]
    assert last["accepted"] is False and last["challenge_failure"] == failure
    attempt = enrolled.repository.attempts(enrolled.repository.get_user("ana").id)[-1]
    assert not attempt.accepted and attempt.reason == failure


def test_face_lockout_and_pin_fallback(enrolled: Server) -> None:
    """N failures lock the face login; the PIN still works and lifts the lock."""
    stranger = StyledPerson(embedding_at=lambda t: OTHER)
    n = enrolled.settings.max_failed_attempts
    results = [run_auth(enrolled, stranger)[-1] for _ in range(n)]
    assert results[-2]["locked_for_s"] == 0 and results[-1]["locked_for_s"] > 0
    refused = run_auth(enrolled, StyledPerson(seed=2))[-1]
    assert refused["code"] == "LOCKED" and refused["retry_after_s"] > 0
    body = {"username": "ana", "pin": PIN}
    assert enrolled.client.post("/api/auth/pin", json=body).json() == {"accepted": True}
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["accepted"] is True


def test_leaving_after_the_prompt_counts_as_failure(enrolled: Server) -> None:
    """Attackers cannot disconnect until they get a challenge they have prepared."""
    user_id = enrolled.repository.get_user("ana").id
    before = len(enrolled.repository.attempts(user_id))
    run_auth(enrolled, StyledPerson(), stop=lambda m: m["type"] == "status")
    assert len(enrolled.repository.attempts(user_id)) == before  # nothing revealed yet
    for _ in range(enrolled.settings.max_failed_attempts):
        run_auth(enrolled, StyledPerson(), stop=lambda m: m.get("prompt_started"))
    attempts = enrolled.repository.attempts(user_id)[before:]
    assert [a.reason for a in attempts] == ["ABORTED"] * enrolled.settings.max_failed_attempts
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["code"] == "LOCKED"


def test_bad_frame_after_the_prompt_counts_as_failure(enrolled: Server) -> None:
    """Breaking the protocol is no way out of a challenge either."""
    camera = Camera(StyledPerson())
    with enrolled.client.websocket_connect("/ws/auth") as ws:
        ws.send_json({"type": "start", "username": "ana"})
        camera.see(ws.receive_json())
        while not camera.messages[-1].get("prompt_started"):
            ws.send_bytes(camera.frame())
            camera.see(ws.receive_json())
        ws.send_text('{"passed": true}')
        assert ws.receive_json()["code"] == "BAD_FRAME"
    attempts = enrolled.repository.attempts(enrolled.repository.get_user("ana").id)
    assert attempts[-1].reason == "ABORTED"


def test_only_one_session_per_user(enrolled: Server) -> None:
    """A second parallel challenge is refused; afterwards the user can try again."""
    with enrolled.client.websocket_connect("/ws/auth") as first:
        first.send_json({"type": "start", "username": "ana"})
        assert first.receive_json()["type"] == "ready"
        assert run_auth(enrolled, StyledPerson())[-1]["code"] == "BUSY"
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["accepted"] is True


def test_auth_needs_an_enrolled_user(server: Server) -> None:
    """Unknown and not yet enrolled users get clear errors."""
    assert run_auth(server, Person())[-1]["code"] == "USER_NOT_FOUND"
    server.create_user()
    assert run_auth(server, Person())[-1]["code"] == "NOT_ENROLLED"


# ================================================================= protocol
@pytest.mark.parametrize("path", ["/ws/auth", "/ws/enroll"])
def test_foreign_web_pages_are_refused(server: Server, path: str) -> None:
    """Other origins cannot open a WebSocket; the frontend can."""
    with (
        pytest.raises(WebSocketDisconnect),
        server.client.websocket_connect(path, headers={"Origin": "https://evil.example"}),
    ):
        pass
    origin = {"Origin": server.settings.cors_origins[0]}
    with server.client.websocket_connect(path, headers=origin) as ws:
        ws.send_json({"type": "start", "username": "nobody", "pin": PIN})
        assert ws.receive_json()["type"] == "error"


@pytest.mark.parametrize(
    "text", ["", "hello", "{}", '{"type": "start", "username": "ana", "passed": true}']
)
def test_bad_start_message(server: Server, text: str) -> None:
    """Anything but a valid start message is refused, including extra claims."""
    with server.client.websocket_connect("/ws/auth") as ws:
        ws.send_text(text)
        assert ws.receive_json()["code"] == "BAD_START"


def test_silent_clients_time_out(tmp_path: Path) -> None:
    """No start message, or no frames: the server ends the session by itself."""
    server = make_server(make_settings(tmp_path, ws_start_timeout_s=0.1, ws_idle_timeout_s=0.1))
    server.create_user()
    with server.client.websocket_connect("/ws/auth") as ws:
        assert ws.receive_json()["code"] == "TIMEOUT"
    with server.client.websocket_connect("/ws/enroll") as ws:
        ws.send_json({"type": "start", "username": "ana", "pin": PIN})
        assert ws.receive_json()["type"] == "ready"
        assert ws.receive_json()["code"] == "TIMEOUT"


def test_oversized_frame(tmp_path: Path) -> None:
    """Huge messages are refused before any decoding."""
    server = make_server(make_settings(tmp_path, ws_max_frame_bytes=1000))
    server.create_user()
    with server.client.websocket_connect("/ws/enroll") as ws:
        ws.send_json({"type": "start", "username": "ana", "pin": PIN})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"x" * 1001)
        assert ws.receive_json()["code"] == "FRAME_TOO_LARGE"


# =============================================================== robustness
def test_server_crash_during_a_challenge_counts_and_frees_the_user(
    enrolled: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected error never accepts, is logged, and does not leave the user BUSY."""
    person = StyledPerson()
    crash = False

    def process(self: FakeProcessor, data: bytes, timestamp: float, *, embed: bool):
        """Work normally until told to crash."""
        if crash:
            raise RuntimeError("model crashed")
        return original(self, data, timestamp, embed=embed)

    original = FakeProcessor.process
    monkeypatch.setattr(FakeProcessor, "process", process)

    def crash_after_prompt(message: dict) -> bool:
        """Crash on the frame after the first prompt; never disconnect."""
        nonlocal crash
        crash = crash or bool(message.get("prompt_started"))
        return False

    with pytest.raises((RuntimeError, WebSocketDisconnect)):
        run_auth(enrolled, person, stop=crash_after_prompt)
    attempts = enrolled.repository.attempts(enrolled.repository.get_user("ana").id)
    assert (attempts[-1].accepted, attempts[-1].reason) == (False, "ABORTED")
    crash = False
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["accepted"] is True


def test_account_deleted_during_a_challenge(enrolled: Server) -> None:
    """A user who no longer exists is never accepted, and nothing is logged for them."""
    user_id = enrolled.repository.get_user("ana").id

    def delete_after_prompt(message: dict) -> bool:
        """Delete the account while the challenge is running."""
        if message.get("prompt_started") and message["step"] == 0:
            enrolled.client.delete("/api/users/ana", headers=PIN_HEADER)
        return False

    last = run_auth(enrolled, StyledPerson(seed=2), stop=delete_after_prompt)[-1]
    assert last["type"] == "error" and last["code"] == "USER_NOT_FOUND"
    assert enrolled.repository.attempts(user_id) == []


def test_only_the_newest_waiting_frame_is_analyzed(
    server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If analysis is slower than the camera, old frames are dropped, not queued."""
    server.create_user()
    runtime = server.client.app.state.runtime
    received, release, analyzed = itertools.count(1), threading.Event(), []
    n_received = 0

    def clock() -> float:
        """Count arriving frames (the clock is read once per frame)."""
        nonlocal n_received
        n_received = next(received)
        return 100.0 + n_received / FPS

    def process(self: FakeProcessor, data: bytes, timestamp: float, *, embed: bool):
        """Block until released, remembering which frames were analyzed."""
        assert release.wait(10)
        analyzed.append(json.loads(data)["index"])
        return FrameFeatures(timestamp, 0, {}, None, None)

    monkeypatch.setattr(runtime, "clock", clock)
    monkeypatch.setattr(FakeProcessor, "process", process)
    with server.client.websocket_connect("/ws/enroll") as ws:
        try:
            ws.send_json({"type": "start", "username": "ana", "pin": PIN})
            assert ws.receive_json()["type"] == "ready"
            # Frame 0 must be in analysis before the others arrive.
            ws.send_bytes(b'{"index": 0}')
            deadline = time.monotonic() + 10
            while n_received < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.1)
            for index in range(1, 6):
                ws.send_bytes(json.dumps({"index": index}).encode())
            while n_received < 6 and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            release.set()
        ws.receive_json()
        ws.receive_json()
    assert analyzed == [0, 5]


def test_locked_pin_also_blocks_enrollment(server: Server) -> None:
    """The enrollment socket gives no extra PIN guesses."""
    server.create_user()
    for _ in range(server.settings.max_failed_attempts):
        assert run_enroll(server, StyledPerson(), pin="000000")[-1]["code"] == "WRONG_PIN"
    locked = run_enroll(server, StyledPerson())[-1]
    assert locked["code"] == "LOCKED" and locked["retry_after_s"] > 0


def test_client_leaving_before_the_start_message(server: Server) -> None:
    """Connecting and leaving at once is harmless."""
    with server.client.websocket_connect("/ws/auth"):
        pass
    assert server.client.get("/health").status_code == 200


@pytest.mark.parametrize(
    ("origin", "allowed"), [("http://localhost:5173", True), ("https://evil.example", False)]
)
def test_only_the_frontend_may_delete_accounts(server: Server, origin: str, allowed: bool) -> None:
    """The browser's preflight for DELETE with the PIN header passes only for our page."""
    response = server.client.options(
        "/api/users/ana",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "X-FaceKey-PIN",
        },
    )
    assert (response.status_code == 200) is allowed
    assert (response.headers.get("access-control-allow-origin") == origin) is allowed


def test_product_flow_writes_only_the_database(enrolled: Server, tmp_path: Path) -> None:
    """Enrolling and authenticating leave no frames or other files behind."""
    assert run_auth(enrolled, StyledPerson(seed=2))[-1]["accepted"] is True
    assert {f.name for f in tmp_path.rglob("*")} <= {"api.db", "api.db-journal"}


# ================================================================ real frames
def jpeg(width: int = 64, height: int = 48) -> bytes:
    """A plain grey JPEG."""
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))
    assert ok
    return data.tobytes()


def test_decode_jpeg() -> None:
    """Normal images decode; garbage, other formats and truncated files do not."""
    assert jpeg_size(jpeg(64, 48)) == (64, 48)
    assert decode_jpeg(jpeg(64, 48), REAL_SETTINGS).shape == (48, 64, 3)
    png = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    for bad in (b"", b"\xff\xd8", b"not an image", png, jpeg()[:30]):
        with pytest.raises(StreamError) as error:
            decode_jpeg(bad, REAL_SETTINGS)
        assert error.value.code == "BAD_FRAME"


def test_decompression_bomb_is_refused_before_decoding() -> None:
    """A tiny file claiming to be 60000x60000 pixels is rejected from its header."""
    data = bytearray(jpeg())
    sof = data.index(b"\xff\xc0")
    data[sof + 5 : sof + 9] = (60000).to_bytes(2, "big") * 2
    assert jpeg_size(bytes(data)) == (60000, 60000)
    with pytest.raises(StreamError) as error:
        decode_jpeg(bytes(data), REAL_SETTINGS)
    assert error.value.code == "FRAME_TOO_LARGE"


def test_missing_models_are_reported(tmp_path: Path) -> None:
    """Without the model files the client gets a clear error, and nothing is downloaded."""
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        server = Server(client, settings)
        server.create_user()
        assert run_enroll(server, Person())[-1]["code"] == "MODELS_MISSING"


def test_jpeg_size_of_unusual_headers() -> None:
    """Padding bytes are skipped; broken segments are refused instead of looping."""
    data = jpeg(64, 48)
    assert jpeg_size(data[:2] + b"\xff\xff" + data[2:]) == (64, 48)
    assert jpeg_size(b"\xff\xd8" + b"\x00" * 20) is None  # no marker
    assert jpeg_size(b"\xff\xd8\xff\xe0" + b"\x00" * 20) is None  # segment length 0


def test_valid_header_without_an_image() -> None:
    """A file that only looks like a JPEG in its header is refused."""
    data = jpeg()
    header = data[: data.index(b"\xff\xc0") + 19]
    assert jpeg_size(header) == (64, 48)
    with pytest.raises(StreamError) as error:
        decode_jpeg(header, REAL_SETTINGS)
    assert error.value.code == "BAD_FRAME"


needs_models = pytest.mark.skipif(
    not REAL_SETTINGS.face_landmarker_path.is_file()
    or not any(REAL_SETTINGS.insightface_model_dir.glob("*.onnx")),
    reason="models not downloaded (scripts/download_models.py --insightface)",
)


@needs_models
def test_real_processor_on_sample_photo() -> None:
    """The real models find the faces of InsightFace's sample photo in a JPEG frame."""
    from insightface.data import get_image

    data = cv2.imencode(".jpg", get_image("t1"))[1].tobytes()
    processor = CameraFrameProcessor(REAL_SETTINGS, SharedEmbedder(REAL_SETTINGS))
    try:
        plain = processor.process(data, 1.0, embed=False)
        full = processor.process(data, 1.1, embed=True)
    finally:
        processor.close()
    assert plain.embedding is None and plain.identity_n_faces is None
    assert full.embedding is not None and full.embedding.shape == (512,)
    assert full.face_count > 1


@needs_models
def test_missing_landmark_model_is_reported(tmp_path: Path) -> None:
    """Face recognition alone is not enough: both models are required."""
    broken = REAL_SETTINGS.model_copy(update={"face_landmarker_filename": "missing.task"})
    with pytest.raises(StreamError) as error:
        CameraFrameProcessor(broken, SharedEmbedder(broken))
    assert error.value.code == "MODELS_MISSING"


@needs_models
def test_real_photo_of_the_enrolled_person_is_denied(tmp_path: Path) -> None:
    """Real models, whole server: a photo passes the identity check but not the challenge."""
    from insightface.data import get_image

    group = get_image("t1")
    face = FaceEmbedder.from_settings(REAL_SETTINGS).embed_all(group)[0]
    x0, y0, x1, y1 = (int(v) for v in face.bbox)
    dx, dy = (x1 - x0) // 2, (y1 - y0) // 2
    crop = group[max(0, y0 - dy) : y1 + dy, max(0, x0 - dx) : x1 + dx]
    photo = cv2.imencode(".jpg", cv2.resize(crop, None, fx=3, fy=3))[1].tobytes()

    settings = make_settings(tmp_path, models_dir=REAL_SETTINGS.models_dir, challenge_expiry_s=5)
    with make_server(settings).client as fake_client:
        server = Server(fake_client, settings)
        server.create_user()
        assert run_enroll(server, StyledPerson(seed=1))[-1]["success"]
        user_id = server.repository.get_user("ana").id
        stored = server.repository.load_enrollment(user_id)
        server.repository.save_enrollment(
            user_id, dataclasses.replace(stored, identity_template=face.embedding)
        )
        runtime = fake_client.app.state.runtime
        embedder = SharedEmbedder(settings)
        runtime.processor_factory = lambda: CameraFrameProcessor(settings, embedder)
        messages = []
        with fake_client.websocket_connect("/ws/auth") as ws:
            ws.send_json({"type": "start", "username": "ana"})
            messages.append(ws.receive_json())
            while messages[-1]["type"] in ("ready", "status"):
                ws.send_bytes(photo)
                messages.append(ws.receive_json())
        assert any(m.get("state") == "WAIT_NEUTRAL" for m in messages)  # identity accepted
        assert messages[-1]["accepted"] is False
        assert messages[-1]["challenge_failure"] in ("NO_NEUTRAL", "EXPIRED")
