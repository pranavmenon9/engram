"""Accounts and JWT login.

Why these choices (all explainable in an interview):
- Passwords are never stored. We store scrypt(password, random salt) - a deliberately slow, memory-hard
  hash from the standard library, so a stolen database is expensive to crack. Compared in constant time.
- After login the server hands out a signed JWT (HS256) holding the user id (`sub`) and an expiry. The
  server keeps no session: it just verifies the signature on every request. The user id used for ALL
  data access (documents, memories, history) comes from this verified token, never from anything
  the client or the LLM can choose - that is what makes data isolation hold.
- Login attempts are limited per username so passwords cannot be guessed in a loop.
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache

import jwt
from fastapi import Header, HTTPException

from app.config import get_settings

USERNAME = re.compile(r"^[a-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8
MAX_FAILED, FAIL_WINDOW = 5, 300  # 5 wrong passwords per username per 5 minutes

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL
)"""
_USAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    user_id TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (user_id, day)
)"""


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1)
    return hmac.compare_digest(digest, bytes.fromhex(digest_hex))


class UserStore:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.failures: dict[str, list[float]] = {}
        with self.lock:
            self.conn.execute(_SCHEMA)
            self.conn.execute(_USAGE_SCHEMA)
            self.conn.commit()

    def create(self, username: str, password: str) -> str:
        """Returns the new user id. Raises ValueError with a message safe to show the user."""
        username = username.strip().lower()
        if not USERNAME.match(username):
            raise ValueError("Username must be 3-32 characters: letters, digits, _ . -")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"Password must be at least {MIN_PASSWORD} characters")
        user_id = uuid.uuid4().hex
        try:
            with self.lock:
                self.conn.execute("INSERT INTO users VALUES (?,?,?,?)", (
                    user_id, username, hash_password(password), datetime.now(timezone.utc).isoformat()))
                self.conn.commit()
        except sqlite3.IntegrityError:
            raise ValueError("That username is taken") from None
        return user_id

    def _too_many_failures(self, username: str) -> bool:
        now = time.time()
        recent = [t for t in self.failures.get(username, []) if now - t < FAIL_WINDOW]
        self.failures[username] = recent
        return len(recent) >= MAX_FAILED

    def login(self, username: str, password: str) -> str | None:
        """Returns the user id, or None for a wrong username/password (same answer for both, so
        nobody can find out which usernames exist). Raises PermissionError when rate-limited."""
        username = username.strip().lower()
        if self._too_many_failures(username):
            raise PermissionError("Too many failed attempts; try again in a few minutes")
        with self.lock:
            row = self.conn.execute("SELECT id, password_hash FROM users WHERE username=?", (username,)).fetchone()
        # hash even for unknown users so response time does not reveal whether the username exists
        ok = check_password(password, row[1] if row else hash_password("x"))
        if row and ok:
            self.failures.pop(username, None)
            return row[0]
        self.failures.setdefault(username, []).append(time.time())
        return None

    def use_question(self, user_id: str, limit: int) -> bool:
        """Count one question for today (UTC). False when the user already used `limit` today.
        Why: all users share one free Groq budget, so one person must not be able to use it all up.
        limit 0 switches the cap off. Check and increment happen under one lock, so two
        simultaneous requests cannot both slip past the limit."""
        if limit <= 0:
            return True
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.lock:
            row = self.conn.execute("SELECT count FROM usage WHERE user_id=? AND day=?", (user_id, today)).fetchone()
            used = row[0] if row else 0
            if used >= limit:
                return False
            self.conn.execute("INSERT INTO usage VALUES (?,?,1) ON CONFLICT(user_id, day) DO UPDATE SET count=count+1",
                              (user_id, today))
            self.conn.commit()
        return True

    def questions_left(self, user_id: str, limit: int) -> int | None:
        """How many questions remain today, or None when there is no cap."""
        if limit <= 0:
            return None
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.lock:
            row = self.conn.execute("SELECT count FROM usage WHERE user_id=? AND day=?", (user_id, today)).fetchone()
        return max(0, limit - (row[0] if row else 0))

    def username_of(self, user_id: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT username FROM users WHERE id=?", (user_id,)).fetchone()
        return row[0] if row else None


@lru_cache
def get_users() -> UserStore:
    return UserStore(get_settings().sqlite_path)


@lru_cache
def _secret() -> str:
    """JWT_SECRET from the environment. Without one we invent a random key for this process, which
    works for a quick local try but logs everyone out on restart (and breaks with 2+ workers)."""
    return get_settings().jwt_secret or secrets.token_urlsafe(48)


def create_token(user_id: str) -> str:
    ttl = get_settings().jwt_expire_minutes * 60
    now = int(time.time())
    return jwt.encode({"sub": user_id, "iat": now, "exp": now + ttl}, _secret(), algorithm="HS256")


def current_user(authorization: str | None = Header(None)) -> str:
    """FastAPI dependency: the verified user id from 'Authorization: Bearer <token>', or 401."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Not logged in", headers={"WWW-Authenticate": "Bearer"})
    try:
        # algorithms is pinned: never accept whatever algorithm the token claims (e.g. "none")
        claims = jwt.decode(token, _secret(), algorithms=["HS256"], options={"require": ["sub", "exp"]})
    except jwt.PyJWTError:
        raise HTTPException(401, "Session expired or invalid; log in again", headers={"WWW-Authenticate": "Bearer"})
    return claims["sub"]
