"""What all requests of one running server share: settings, database, models, clock."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from facekey.api.approvals import ApprovalStore
from facekey.api.errors import StreamError
from facekey.api.frames import CameraFrameProcessor, FrameProcessor, SharedEmbedder
from facekey.api.transfers import TransferStore
from facekey.config import Settings
from facekey.storage.repository import Repository


class Runtime:
    """Shared server state, stored in ``app.state.runtime``."""

    def __init__(
        self,
        settings: Settings,
        processor_factory: Callable[[], FrameProcessor] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Nothing heavy happens here: database and models are opened on first use.

        Args:
            settings: Server configuration.
            processor_factory: Creates a processor per video stream (replaced in tests).
            clock: Monotonic clock that timestamps the frames (replaced in tests).
        """
        self.settings = settings
        self.clock = clock
        self.approvals = ApprovalStore(settings.approval_ttl_s, clock)
        self.transfers = TransferStore(settings.transfer_ttl_s, clock)
        embedder = SharedEmbedder(settings)
        self.processor_factory = processor_factory or (
            lambda: CameraFrameProcessor(settings, embedder)
        )
        self._repository: Repository | None = None
        self._repository_lock = threading.Lock()
        self._streaming_users: set[str] = set()

    @property
    def repository(self) -> Repository:
        """The database; raises ``EncryptionKeyError`` while no key is configured."""
        with self._repository_lock:
            if self._repository is None:
                self._repository = Repository(self.settings)
            return self._repository

    @contextmanager
    def claim_stream(self, user_id: str) -> Iterator[None]:
        """Allow only one enrollment or authentication per user at a time.

        Otherwise an attacker could open many challenges at once, before any failure is
        counted, and continue only with the most convenient one.
        """
        if user_id in self._streaming_users:
            raise StreamError("BUSY", "Another session of this user is still running")
        self._streaming_users.add(user_id)
        try:
            yield
        finally:
            self._streaming_users.discard(user_id)

    def close(self) -> None:
        """Close the database when the server stops."""
        with self._repository_lock:
            if self._repository is not None:
                self._repository.close()
                self._repository = None
