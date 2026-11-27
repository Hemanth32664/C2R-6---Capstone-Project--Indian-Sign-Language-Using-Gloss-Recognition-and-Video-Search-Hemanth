"""Passwords and login sessions (standard library only).

* Passwords: PBKDF2-HMAC-SHA256, 310 000 iterations, 16-byte random salt.
* Sessions: 32-byte random token in an HttpOnly, SameSite=Lax cookie; only its SHA-256 is stored.
* Login throttling: 5 failed attempts per username -> 60 s lock-out (in memory).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time

ITERATIONS = 310_000
COOKIE = "lang70_session"
SESSION_DAYS = 7
MAX_FAILS, LOCK_SECONDS = 5, 60
_fails: dict[str, list[float]] = {}
_lock = threading.Lock()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(calc.hex(), digest)
    except (ValueError, TypeError):
        return False


def new_token() -> tuple[str, str]:
    """(token for the cookie, hash for the database)."""
    token = secrets.token_urlsafe(32)
    return token, token_hash(token)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def locked_out(username: str) -> int:
    """Seconds left before this username may try again (0 = allowed)."""
    with _lock:
        now = time.time()
        recent = [t for t in _fails.get(username, []) if now - t < LOCK_SECONDS]
        _fails[username] = recent
        return int(LOCK_SECONDS - (now - recent[0])) + 1 if len(recent) >= MAX_FAILS else 0


def record_failure(username: str) -> None:
    with _lock:
        _fails.setdefault(username, []).append(time.time())


def clear_failures(username: str) -> None:
    with _lock:
        _fails.pop(username, None)


def password_problem(password: str) -> str | None:
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if password.lower() in {"password", "12345678", "lang@admin", "qwertyui"}:
        return "This password is too common. Choose another one."
    return None
