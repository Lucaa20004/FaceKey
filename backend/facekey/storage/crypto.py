"""Encryption of templates (Fernet) and hashing of PINs (scrypt).

Templates are numbers, but they still describe a person's face, so they only ever reach
the database encrypted. The key comes from the environment (``FACEKEY_ENCRYPTION_KEY``),
never from the code or the database.

Every encrypted value is bound to a *context* (which user, which kind of data). The
context is checked on decryption, so somebody who can edit the database file cannot
copy their own encrypted template into another user's row.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

#: scrypt block size and parallelism (OWASP recommendation together with N = 2^15).
_SCRYPT_R = 8
_SCRYPT_P = 3
_SALT_BYTES = 16


class EncryptionKeyError(RuntimeError):
    """The encryption key is missing or not a valid Fernet key."""


class DecryptionError(RuntimeError):
    """Stored data cannot be decrypted: wrong key, or the data was altered or moved."""


class TemplateCipher:
    """Encrypts JSON-compatible data with the key from the environment."""

    def __init__(self, key: SecretStr | None) -> None:
        """Check and load the key.

        Raises:
            EncryptionKeyError: if there is no key or it is malformed.
        """
        if key is None:
            raise EncryptionKeyError("FACEKEY_ENCRYPTION_KEY is not set (see .env.example)")
        try:
            self._fernet = Fernet(key.get_secret_value())
        except ValueError:
            # "from None": the original error must not carry key material into logs.
            raise EncryptionKeyError("FACEKEY_ENCRYPTION_KEY is not a valid Fernet key") from None

    def encrypt(self, data: Any, context: str) -> bytes:
        """Encrypt ``data`` and bind it to ``context``."""
        payload = json.dumps({"context": context, "data": data}, allow_nan=False)
        return self._fernet.encrypt(payload.encode())

    def decrypt(self, token: bytes, context: str) -> Any:
        """Decrypt data written by :meth:`encrypt` with the same context.

        Raises:
            DecryptionError: wrong key, altered data, or data of another context.
        """
        try:
            payload = json.loads(self._fernet.decrypt(token))
        except InvalidToken:
            raise DecryptionError("stored data cannot be decrypted (wrong key?)") from None
        if payload["context"] != context:
            raise DecryptionError("stored data belongs to another record")
        return payload["data"]


def _scrypt(pin: str, salt: bytes, log2_n: int) -> bytes:
    """Derive the PIN hash (deliberately slow and memory-hungry)."""
    n = 2**log2_n
    memory = 128 * _SCRYPT_R * (n + _SCRYPT_P + 2)
    return hashlib.scrypt(
        pin.encode(), salt=salt, n=n, r=_SCRYPT_R, p=_SCRYPT_P, maxmem=2 * memory, dklen=32
    )


def hash_pin(pin: str, log2_n: int) -> str:
    """Salted scrypt hash of a PIN, with its cost parameter: ``log2_n$salt$hash``."""
    salt = secrets.token_bytes(_SALT_BYTES)
    parts = (base64.b64encode(b).decode() for b in (salt, _scrypt(pin, salt, log2_n)))
    return "$".join([str(log2_n), *parts])


def pin_matches(pin: str, hashed: str) -> bool:
    """Check a PIN against :func:`hash_pin` output, in constant time."""
    log2_n, salt, expected = hashed.split("$")
    actual = _scrypt(pin, base64.b64decode(salt), int(log2_n))
    return hmac.compare_digest(actual, base64.b64decode(expected))
