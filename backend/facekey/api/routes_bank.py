"""Demo bank: a protected action that needs a fresh FaceKey (or PIN) approval.

1. ``POST /api/bank/transfers`` stores the transfer on the server.
2. The user authenticates for this transfer (``transfer_id`` in ``/ws/auth`` or
   ``/api/auth/pin``) and receives an approval.
3. ``POST /api/bank/transfers/{id}/confirm`` executes it only with that approval.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from facekey.api.routes_users import Repo
from facekey.api.runtime import Runtime
from facekey.api.transfers import Transfer

router = APIRouter(prefix="/api/bank")


class TransferRequest(BaseModel):
    """Body of ``POST /api/bank/transfers``."""

    username: str = Field(max_length=64)
    recipient: str = Field(pattern=r"^\S(.*\S)?$", max_length=64)
    amount_cents: int = Field(gt=0, le=1_000_000_00)


class TransferInfo(BaseModel):
    """A transfer as the server knows it."""

    id: str
    username: str
    recipient: str
    amount_cents: int
    status: str
    """``PENDING`` or ``COMPLETED``."""


class ConfirmRequest(BaseModel):
    """Body of the confirmation."""

    approval: str = Field(max_length=128)


def transfer_info(transfer: Transfer, status: str) -> TransferInfo:
    """Public view of a transfer."""
    return TransferInfo(
        id=transfer.id,
        username=transfer.username,
        recipient=transfer.recipient,
        amount_cents=transfer.amount_cents,
        status=status,
    )


@router.post("/transfers", status_code=201)
def create_transfer(body: TransferRequest, request: Request, repo: Repo) -> TransferInfo:
    """Prepare a transfer. Nothing happens until it is confirmed with an approval."""
    runtime: Runtime = request.app.state.runtime
    user = repo.get_user(body.username)
    transfer = runtime.transfers.create(user.id, user.username, body.recipient, body.amount_cents)
    return transfer_info(transfer, "PENDING")


@router.post("/transfers/{transfer_id}/confirm")
def confirm_transfer(transfer_id: str, body: ConfirmRequest, request: Request) -> TransferInfo:
    """Execute the transfer if the approval was issued to its owner for exactly it."""
    runtime: Runtime = request.app.state.runtime
    transfer = runtime.transfers.get(transfer_id)
    runtime.approvals.consume(body.approval, transfer.user_id, transfer.id)
    runtime.transfers.finish(transfer)
    return transfer_info(transfer, "COMPLETED")
