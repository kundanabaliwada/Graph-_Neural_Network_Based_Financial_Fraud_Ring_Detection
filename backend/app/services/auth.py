"""Local accounts and signed session tokens. Passwords are never stored in plaintext."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from fastapi import HTTPException, Request

from app.config import settings
from app.db import UserRecord, SessionLocal
from app.services.store import new_id

ROLE_RANK = {"viewer": 1, "investigator": 2, "admin": 3}


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, digest = stored.split("$", 1)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return hmac.compare_digest(candidate, digest)


def _secret() -> bytes:
    if settings.auth_secret:
        return settings.auth_secret.encode()
    path = settings.data_dir / "auth.secret"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip().encode()


def issue_token(username: str, role: str, ttl_seconds: int = 12 * 3600) -> str:
    expires = int(time.time()) + ttl_seconds
    payload = f"{username}|{role}|{expires}"
    signature = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}|{signature}"


def read_token(token: str) -> dict | None:
    parts = token.split("|")
    if len(parts) != 4:
        return None
    username, role, expires, signature = parts
    payload = f"{username}|{role}|{expires}"
    expected = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        return None
    if int(expires) < int(time.time()):
        return None
    return {"username": username, "role": role}


def seed_users() -> None:
    configured = {
        "admin": (settings.admin_password, "admin"),
        "investigator": (settings.investigator_password, "investigator"),
        "viewer": (settings.viewer_password, "viewer"),
    }
    session = SessionLocal()
    try:
        for username, (password, role) in configured.items():
            if not password:
                continue
            existing = session.query(UserRecord).filter(UserRecord.username == username).one_or_none()
            if existing is None:
                session.add(UserRecord(id=new_id("usr"), username=username, password_hash=hash_password(password), role=role))
            else:
                existing.password_hash = hash_password(password)
                existing.role = role
        session.commit()
    finally:
        session.close()


def current_user(request: Request) -> dict | None:
    header = request.headers.get("authorization") or ""
    if not header.lower().startswith("bearer "):
        return None
    return read_token(header.split(" ", 1)[1].strip())


def require_role(request: Request, minimum: str) -> dict:
    if not settings.auth_required:
        return {"username": "local-investigator", "role": "admin"}
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in is required.")
    if ROLE_RANK.get(user["role"], 0) < ROLE_RANK[minimum]:
        raise HTTPException(status_code=403, detail="This role cannot perform that action.")
    return user
