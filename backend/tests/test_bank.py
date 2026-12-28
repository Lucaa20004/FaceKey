"""Tests for the demo bank: a transfer needs a fresh approval, whatever the browser says."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from facekey.api.approvals import ApprovalStore, NotApprovedError
from facekey.api.transfers import TransferNotFoundError, TransferStore
from tests.synthetic import OTHER, StyledPerson
from tests.test_api import PIN, PIN_HEADER, Server, make_server, make_settings, run_enroll
from tests.test_api import run_stream as stream


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    """A server with the users 'ana' and 'bob' (not enrolled)."""
    instance = make_server(make_settings(tmp_path))
    with instance.client:
        for name in ("ana", "bob"):
            assert instance.create_user(name).status_code == 201
        yield instance


def prepare(server: Server, username: str = "ana", **body: object) -> dict:
    """Create a pending transfer."""
    defaults = {"username": username, "recipient": "Rent GmbH", "amount_cents": 12_50}
    response = server.client.post("/api/bank/transfers", json=defaults | body)
    assert response.status_code == 201, response.text
    return response.json()


def pin_approval(server: Server, transfer_id: str, username: str = "ana") -> str:
    """Approve a transfer with the PIN."""
    body = {"username": username, "pin": PIN, "transfer_id": transfer_id}
    return server.client.post("/api/auth/pin", json=body).json()["approval"]


def confirm(server: Server, transfer_id: str, approval: str):
    """Try to execute a transfer."""
    return server.client.post(
        f"/api/bank/transfers/{transfer_id}/confirm", json={"approval": approval}
    )


def test_pin_approves_exactly_one_transfer_once(server: Server) -> None:
    """The stored transfer is executed as approved and cannot be repeated."""
    transfer = prepare(server)
    assert transfer["status"] == "PENDING"
    approval = pin_approval(server, transfer["id"])
    done = confirm(server, transfer["id"], approval)
    assert done.status_code == 200
    assert done.json() == transfer | {"status": "COMPLETED"}
    assert confirm(server, transfer["id"], approval).json()["code"] == "TRANSFER_NOT_FOUND"


def test_browser_claims_are_worthless(server: Server) -> None:
    """Invented approvals and extra claims do not execute anything."""
    transfer = prepare(server)
    url = f"/api/bank/transfers/{transfer['id']}/confirm"
    assert server.client.post(url, json={"accepted": True}).status_code == 422
    for fake in ("", "true", transfer["id"]):
        response = confirm(server, transfer["id"], fake)
        assert response.status_code == 403 and response.json()["code"] == "NOT_APPROVED"


def test_approval_is_bound_to_transfer_and_user(server: Server) -> None:
    """Neither an older transfer's nor another user's approval works; both are used up."""
    old = prepare(server)
    old_approval = pin_approval(server, old["id"])
    new = prepare(server, amount_cents=999_00)
    assert confirm(server, old["id"], old_approval).status_code == 404  # replaced
    assert confirm(server, new["id"], old_approval).status_code == 403
    by_bob = pin_approval(server, new["id"], username="bob")
    assert confirm(server, new["id"], by_bob).status_code == 403
    assert confirm(server, new["id"], pin_approval(server, new["id"])).status_code == 200


def test_face_approves_a_transfer(server: Server) -> None:
    """An accepted face login carries an approval; a denied one does not."""
    assert run_enroll(server, StyledPerson(seed=1))[-1]["success"]
    transfer = prepare(server)
    start = {"username": "ana", "transfer_id": transfer["id"]}
    denied = stream(server, "/ws/auth", start, StyledPerson(embedding_at=lambda t: OTHER))[-1]
    assert denied["accepted"] is False and "approval" not in denied
    accepted = stream(server, "/ws/auth", start, StyledPerson(seed=2))[-1]
    assert accepted["accepted"] is True
    assert confirm(server, transfer["id"], accepted["approval"]).status_code == 200


def test_login_without_a_transfer_gives_no_approval(server: Server) -> None:
    """There are no general-purpose approvals."""
    body = {"username": "ana", "pin": PIN}
    assert server.client.post("/api/auth/pin", json=body).json() == {"accepted": True}


def test_deleting_the_account_cancels_its_transfer(server: Server) -> None:
    """Nothing can be executed for a deleted user."""
    transfer = prepare(server)
    approval = pin_approval(server, transfer["id"])
    assert server.client.delete("/api/users/ana", headers=PIN_HEADER).status_code == 204
    assert confirm(server, transfer["id"], approval).status_code == 404
    assert server.client.app.state.runtime.approvals._approvals == {}


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"amount_cents": 0}, "amount_cents"),
        ({"amount_cents": -5}, "amount_cents"),
        ({"amount_cents": 100_000_001}, "amount_cents"),
        ({"recipient": "  "}, "recipient"),
    ],
)
def test_invalid_transfers(server: Server, body: dict, field: str) -> None:
    """Impossible amounts and empty recipients are refused, naming the field."""
    values = {"username": "ana", "recipient": "Rent", "amount_cents": 1} | body
    response = server.client.post("/api/bank/transfers", json=values)
    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_INPUT" and response.json()["field"] == field


def test_transfer_needs_an_existing_user(server: Server) -> None:
    """Unknown users cannot prepare transfers."""
    body = {"username": "nobody", "recipient": "Rent", "amount_cents": 1}
    assert server.client.post("/api/bank/transfers", json=body).json()["code"] == "USER_NOT_FOUND"


def test_approvals_and_transfers_expire() -> None:
    """Both are only valid for their configured time."""
    now = 0.0
    approvals = ApprovalStore(60, lambda: now)
    transfers = TransferStore(300, lambda: now)
    transfer = transfers.create("u", "ana", "Rent", 100)
    good, late = approvals.issue("u", transfer.id), approvals.issue("u", transfer.id)
    now = 59.0
    approvals.consume(good, "u", transfer.id)
    now = 60.0
    with pytest.raises(NotApprovedError):
        approvals.consume(late, "u", transfer.id)
    assert transfers.get(transfer.id) == transfer
    now = 300.0
    with pytest.raises(TransferNotFoundError):
        transfers.get(transfer.id)


def test_finishing_an_old_transfer_keeps_the_new_one() -> None:
    """A replaced transfer cannot remove its successor."""
    transfers = TransferStore(300, lambda: 0.0)
    old = transfers.create("u", "ana", "Rent", 100)
    new = transfers.create("u", "ana", "Rent", 200)
    transfers.finish(old)
    assert transfers.get(new.id) == new
