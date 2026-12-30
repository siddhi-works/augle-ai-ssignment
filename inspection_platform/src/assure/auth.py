"""Passwords and login tokens, with the standard library only.

A token says who somebody is and until when. It does not say what they may do: role and sites are read from the
database at each request, so a blocked member is out at once and not only when the token ends.
"""

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
from collections import deque
from threading import Semaphore
from uuid import UUID

N, R, P = 2**15, 8, 3  # scrypt: 32 MB and about a tenth of a second per try
LIFETIME = 2 * 3600
_AT_ONCE = Semaphore(2)  # each try needs 32 MB: many at the same time would stop a small server


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    with _AT_ONCE:
        return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=256 * n * r, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${N}${R}${P}${salt.hex()}${_scrypt(password, salt, N, R, P).hex()}"


NOBODY = hash_password(secrets.token_hex(16))


def password_fits(password: str, stored: str | None) -> bool:
    """An unknown address takes as long as a wrong password, so the time does not show which addresses exist."""
    try:
        name, n, r, p, salt, known = (stored or NOBODY).split("$")
        fits = hmac.compare_digest(_scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p)), bytes.fromhex(known))
    except ValueError:
        return False
    return fits and stored is not None and name == "scrypt"


def _sign(body: str, secret: str) -> str:
    return base64.urlsafe_b64encode(hmac.digest(secret.encode(), body.encode(), "sha256")).decode().rstrip("=")


def make_token(member: UUID, organisation: UUID, secret: str, now: float | None = None) -> tuple[str, int]:
    ends = int(time.time() if now is None else now) + LIFETIME
    content = json.dumps({"member": str(member), "organisation": str(organisation), "ends": ends})
    body = base64.urlsafe_b64encode(content.encode()).decode().rstrip("=")
    return f"{body}.{_sign(body, secret)}", ends


def read_token(token: str, secret: str, now: float | None = None) -> tuple[UUID, UUID] | None:
    """(member, organisation), or None if the token was changed, is too old, or is none at all."""
    body, _, mark = token.partition(".")
    if not token.isascii() or not hmac.compare_digest(
        mark, _sign(body, secret)
    ):  # first the signature, then the content
        return None
    try:
        content = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if content["ends"] <= (time.time() if now is None else now):
            return None
        return UUID(content["member"]), UUID(content["organisation"])
    except (binascii.Error, ValueError, KeyError, TypeError):
        return None


class Throttle:
    """After a few wrong tries the same address has to wait. Kept in memory: a restart or a second server starts at zero."""

    def __init__(self, tries: int = 5, seconds: float = 300, most: int = 10_000) -> None:
        self.tries, self.seconds, self.most = tries, seconds, most
        self.wrong: dict[str, deque[float]] = {}

    def blocked(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        times = self.wrong.get(key)
        while times and times[0] <= now - self.seconds:
            times.popleft()
        return bool(times) and len(times or ()) >= self.tries

    def failed(self, key: str, now: float | None = None) -> None:
        if key not in self.wrong and len(self.wrong) >= self.most:
            self.wrong.pop(next(iter(self.wrong)))
        self.wrong.setdefault(key, deque(maxlen=self.tries)).append(time.monotonic() if now is None else now)

    def passed(self, key: str) -> None:
        self.wrong.pop(key, None)
