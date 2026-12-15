"""Tests for encryption, PIN hashing, the repository and lockout (temporary databases)."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlmodel import SQLModel

from facekey.config import Settings
from facekey.core.actions import ActionId
from facekey.core.enrollment import EnrollmentResult, EnrollmentSession
from facekey.storage.crypto import (
    DecryptionError,
    EncryptionKeyError,
    TemplateCipher,
    hash_pin,
    pin_matches,
)
from facekey.storage.models import User
from facekey.storage.repository import (
    LockedError,
    Repository,
    UsernameTakenError,
    UserNotFoundError,
    WrongPinError,
    enabled_actions,
)
from tests.synthetic import SeededRandom, StyledPerson, simulate_enrollment

PIN = "271828"
THREE = [ActionId.SMILE, ActionId.FROWN, ActionId.OPEN_MOUTH]


class FakeClock:
    """A Unix clock that only moves when told to."""

    now = 1_000_000.0

    def __call__(self) -> float:
        """Current fake time."""
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    """A controllable clock."""
    return FakeClock()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with a temporary database, a fresh key and fast PIN hashing."""
    return Settings(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        pin_hash_log2_n=10,
    )


@pytest.fixture
def repo(settings: Settings, clock: FakeClock):
    """A repository on the temporary database."""
    repository = Repository(settings, clock)
    yield repository
    repository.close()


@pytest.fixture(scope="module")
def enrollment() -> EnrollmentResult:
    """A simulated enrollment with three actions."""
    session = EnrollmentSession(THREE, Settings(_env_file=None), SeededRandom(1))
    last, _ = simulate_enrollment(session, StyledPerson(seed=1))
    assert last.result is not None
    return last.result


# =================================================================== crypto
def test_cipher_round_trip_hides_content() -> None:
    """Data comes back unchanged and is not readable in the token."""
    cipher = TemplateCipher(SecretStr(Fernet.generate_key().decode()))
    token = cipher.encrypt({"secret-name": [0.1, 0.2]}, "u1:identity")
    assert b"secret-name" not in token
    assert cipher.decrypt(token, "u1:identity") == {"secret-name": [0.1, 0.2]}


def test_cipher_rejects_wrong_key_tampering_and_context() -> None:
    """Another key, a changed token or another record's data are all refused."""
    cipher = TemplateCipher(SecretStr(Fernet.generate_key().decode()))
    other = TemplateCipher(SecretStr(Fernet.generate_key().decode()))
    token = cipher.encrypt([1], "u1:identity")
    for attempt in (
        lambda: other.decrypt(token, "u1:identity"),
        lambda: cipher.decrypt(token[:-4] + b"AAAA", "u1:identity"),
        lambda: cipher.decrypt(token, "u2:identity"),
    ):
        with pytest.raises(DecryptionError):
            attempt()


@pytest.mark.parametrize("key", [None, SecretStr("not-a-key")])
def test_missing_or_bad_key(key: SecretStr | None) -> None:
    """There is no unencrypted fallback, and errors do not reveal the key."""
    with pytest.raises(EncryptionKeyError) as error:
        TemplateCipher(key)
    assert "not-a-key" not in str(error.value)


def test_pin_hash() -> None:
    """Hashes are salted, verify the right PIN only, and do not contain it."""
    first, second = hash_pin(PIN, 10), hash_pin(PIN, 10)
    assert first != second and PIN not in first
    assert pin_matches(PIN, first) and not pin_matches("271829", first)


# ================================================================= accounts
def test_create_and_get_user(repo: Repository) -> None:
    """Names are case-insensitive and unique; actions are stored once, in order."""
    repo.create_user("Ana", PIN, [ActionId.FROWN, ActionId.SMILE, ActionId.SMILE])
    user = repo.get_user("ANA")
    assert user.username == "ana"
    assert enabled_actions(user) == [ActionId.SMILE, ActionId.FROWN]
    with pytest.raises(UsernameTakenError):
        repo.create_user("ana", PIN, THREE)
    with pytest.raises(UserNotFoundError):
        repo.get_user("bob")


def test_user_without_actions_is_possible(repo: Repository) -> None:
    """Accessibility: someone who cannot do any action can still use the PIN."""
    assert enabled_actions(repo.create_user("ana", PIN, [])) == []


def test_tables_have_no_image_columns() -> None:
    """Privacy: binary columns are only the encrypted ones."""
    tables = SQLModel.metadata.tables
    assert set(tables) == {"user", "identitytemplate", "actionprofile", "authattempt"}
    for table in tables.values():
        for column in table.columns:
            if "BLOB" in str(column.type).upper() or "BINARY" in str(column.type).upper():
                assert column.name.startswith("encrypted_")


# ================================================================ templates
def test_enrollment_round_trip(repo: Repository, enrollment: EnrollmentResult) -> None:
    """Stored templates come back exactly as the core logic produced them."""
    user = repo.create_user("ana", PIN, list(ActionId))
    assert repo.load_enrollment(user.id) is None and not repo.is_enrolled(user.id)
    repo.save_enrollment(user.id, enrollment)
    stored = repo.load_enrollment(user.id)
    assert stored is not None and repo.is_enrolled(user.id)
    np.testing.assert_array_equal(stored.identity_template, enrollment.identity_template)
    assert stored.neutral_baseline == enrollment.neutral_baseline
    assert stored.profiles == enrollment.profiles
    assert enabled_actions(repo.get_user("ana")) == THREE  # what was really enrolled


def test_re_enrollment_replaces_everything(repo: Repository, enrollment: EnrollmentResult) -> None:
    """Actions missing from the new enrollment do not survive from the old one."""
    user = repo.create_user("ana", PIN, THREE)
    repo.save_enrollment(user.id, enrollment)
    fewer = {a: enrollment.profiles[a] for a in THREE[:2]}
    repo.save_enrollment(
        user.id,
        EnrollmentResult(enrollment.identity_template, enrollment.neutral_baseline, fewer),
    )
    stored = repo.load_enrollment(user.id)
    assert stored is not None and set(stored.profiles) == set(THREE[:2])


def test_database_file_contains_no_plain_templates(
    repo: Repository, enrollment: EnrollmentResult, tmp_path: Path
) -> None:
    """Neither the template fields nor the PIN can be read from the file."""
    user = repo.create_user("ana", PIN, THREE)
    repo.save_enrollment(user.id, enrollment)
    raw = (tmp_path / "test.db").read_bytes()
    assert b"ana" in raw  # sanity check: this is the right file
    for text in (b"mouthSmileLeft", b"signature_threshold", b'template"', PIN.encode()):
        assert text not in raw


def test_swapped_template_is_refused(
    repo: Repository, enrollment: EnrollmentResult, tmp_path: Path
) -> None:
    """Copying an attacker's encrypted template into a victim's row does not work."""
    victim = repo.create_user("victim", PIN, THREE)
    attacker = repo.create_user("attacker", PIN, THREE)
    for user in (victim, attacker):
        repo.save_enrollment(user.id, enrollment)
    with sqlite3.connect(tmp_path / "test.db") as db:
        db.execute(
            "UPDATE identitytemplate SET encrypted_data = (SELECT encrypted_data FROM "
            "identitytemplate WHERE user_id = ?) WHERE user_id = ?",
            (attacker.id, victim.id),
        )
    db.close()
    with pytest.raises(DecryptionError):
        repo.load_enrollment(victim.id)


def test_delete_removes_all_data(
    repo: Repository, enrollment: EnrollmentResult, tmp_path: Path
) -> None:
    """No row of the user is left in any table; other users are untouched."""
    user, other = (repo.create_user(n, PIN, THREE) for n in ("ana", "bob"))
    for u in (user, other):
        repo.save_enrollment(u.id, enrollment)
        repo.record_face_attempt(u.id, accepted=True)
    repo.delete_user(user.id)
    with pytest.raises(UserNotFoundError):
        repo.get_user("ana")
    assert repo.load_enrollment(other.id) is not None and len(repo.attempts(other.id)) == 1
    assert user.id.encode() not in (tmp_path / "test.db").read_bytes()


def test_saving_for_deleted_user_fails(repo: Repository, enrollment: EnrollmentResult) -> None:
    """An enrollment finishing after the account was deleted stores nothing."""
    user = repo.create_user("ana", PIN, THREE)
    repo.delete_user(user.id)
    with pytest.raises(UserNotFoundError):
        repo.save_enrollment(user.id, enrollment)
    assert repo.load_enrollment(user.id) is None


# ================================================================== lockout
def test_pin_lockout_and_expiry(repo: Repository, clock: FakeClock) -> None:
    """After N wrong PINs even the right one is refused until the lock ends."""
    repo.create_user("ana", PIN, THREE)
    for _ in range(repo.settings.max_failed_attempts):
        with pytest.raises(WrongPinError):
            repo.check_pin("ana", "000000")
    with pytest.raises(LockedError) as locked:
        repo.check_pin("ana", PIN)
    assert locked.value.retry_after_s == pytest.approx(repo.settings.lockout_duration_s)
    clock.now += repo.settings.lockout_duration_s + 1
    assert repo.check_pin("ana", PIN).username == "ana"


def test_correct_pin_resets_counter(repo: Repository) -> None:
    """Only failures in a row count."""
    user = repo.create_user("ana", PIN, THREE)
    for _ in range(3):
        for _ in range(repo.settings.max_failed_attempts - 1):
            with pytest.raises(WrongPinError):
                repo.check_pin("ana", "000000")
        repo.check_pin("ana", PIN)
    log = repo.attempts(user.id)
    assert sum(a.accepted for a in log) == 3
    assert {a.reason for a in log if not a.accepted} == {"WRONG_PIN"}


def test_parallel_guesses_do_not_bypass_lockout(repo: Repository) -> None:
    """Twenty guesses at once still get only N checks."""
    user = repo.create_user("ana", PIN, THREE)

    def guess(i: int) -> type[Exception] | None:
        """One wrong guess; returns the error type."""
        try:
            repo.check_pin("ana", f"{i:06d}")
        except (WrongPinError, LockedError) as error:
            return type(error)
        return None

    with ThreadPoolExecutor(10) as pool:
        outcomes = list(pool.map(guess, range(20)))
    assert outcomes.count(WrongPinError) == repo.settings.max_failed_attempts
    assert len(repo.attempts(user.id)) == repo.settings.max_failed_attempts


def test_unknown_user_looks_like_wrong_pin(repo: Repository) -> None:
    """The PIN check does not reveal whether a name exists."""
    with pytest.raises(WrongPinError):
        repo.check_pin("nobody", PIN)


def test_face_lockout_leaves_pin_fallback(repo: Repository) -> None:
    """A face lock does not block the PIN, and the right PIN lifts it."""
    user = repo.create_user("ana", PIN, THREE)
    n = repo.settings.max_failed_attempts
    locks = [repo.record_face_attempt(user.id, accepted=False, reason="X") for _ in range(n)]
    assert locks[:-1] == [0.0] * (n - 1) and locks[-1] > 0
    with pytest.raises(LockedError):
        repo.require_face_unlocked(user.id)
    repo.check_pin("ana", PIN)
    repo.require_face_unlocked(user.id)


def test_face_success_does_not_reset_pin_failures(repo: Repository) -> None:
    """Somebody guessing PINs gets no extra guesses when the user logs in by face."""
    user = repo.create_user("ana", PIN, THREE)
    for _ in range(repo.settings.max_failed_attempts - 1):
        with pytest.raises(WrongPinError):
            repo.check_pin("ana", "000000")
    repo.record_face_attempt(user.id, accepted=True)
    with pytest.raises(WrongPinError):
        repo.check_pin("ana", "000000")
    with pytest.raises(LockedError):
        repo.check_pin("ana", PIN)


def test_lock_survives_restart(settings: Settings, clock: FakeClock) -> None:
    """Restarting the server does not clear a lock."""
    first = Repository(settings, clock)
    user = first.create_user("ana", PIN, THREE)
    for _ in range(settings.max_failed_attempts):
        first.record_face_attempt(user.id, accepted=False)
    first.close()
    second = Repository(settings, clock)
    with pytest.raises(LockedError):
        second.require_face_unlocked(user.id)
    second.close()


def test_user_repr_has_no_plain_pin(repo: Repository) -> None:
    """Accidentally logging a user does not leak the PIN."""
    user = repo.create_user("ana", PIN, THREE)
    assert isinstance(user, User) and PIN not in repr(user)
