"""Shared API dependencies: the model service singleton, consent checks, admin token, upload handling."""
from __future__ import annotations

import os
import secrets
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, Header, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from backend import security
from backend.database.database import get_db
from backend.database.models import AuthSession, Consent, User
from backend.services.model_service import ModelService
from ml import config

_service: ModelService | None = None
ADMIN_TOKEN = os.environ.get("LANG70_ADMIN_TOKEN", "lang@admin")


def get_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service


def require_consent(consent_id: str | None, db: Session) -> Consent:
    """Negative test NT-3: no upload is processed without a valid, non-withdrawn consent record."""
    if not consent_id:
        raise HTTPException(403, "Consent is required before uploading a video. Call POST /api/consent first.")
    consent = db.get(Consent, consent_id)
    if consent is None or consent.withdrawn_at is not None:
        raise HTTPException(403, "Consent not found or withdrawn.")
    return consent


def current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    """The logged-in user (session cookie), or None."""
    token = request.cookies.get(security.COOKIE)
    if not token:
        return None
    sess = db.get(AuthSession, security.token_hash(token))
    if sess is None:
        return None
    expires = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
    if expires < datetime.now(timezone.utc):
        db.delete(sess)
        db.commit()
        return None
    user = db.get(User, sess.user_id)
    return user if user is not None and user.active else None


def require_user(user: User | None = Depends(current_user)) -> User:
    if user is None:
        raise HTTPException(401, "Please log in to use this feature.")
    return user


def require_admin(x_admin_token: str | None = Header(default=None),
                  user: User | None = Depends(current_user)) -> User | None:
    """An admin login, or the X-Admin-Token header (for scripts and tests)."""
    if user is not None and user.role == "admin":
        return user
    if x_admin_token is not None and secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        return None
    if user is not None:
        raise HTTPException(403, "Admin access required.")
    raise HTTPException(401, "Please log in as an admin.")


async def save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "").suffix.lower() or ".mp4"
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type {suffix}. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}")
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
    size = 0
    with path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                path.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {config.MAX_UPLOAD_MB} MB")
            out.write(chunk)
    return path


def keep_or_delete(path: Path, keep: bool, dest_dir: Path) -> str | None:
    """Keep the upload only if the user consented to storage; otherwise delete it immediately."""
    if keep:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / path.name
        shutil.move(str(path), dest)
        return str(dest)
    path.unlink(missing_ok=True)
    return None


DB = Depends(get_db)
SERVICE = Depends(get_service)
