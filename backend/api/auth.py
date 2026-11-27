"""Accounts: register, log in / out, change password, and admin user management.

Roles: 'user' (recognise, live camera, record signs, add custom words) and 'admin' (also train models,
review predictions, dashboard, manage users). A first admin account is created at start-up (ensure_admin).
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend import security
from backend.api.deps import DB, current_user, require_admin, require_user
from backend.database.database import SessionLocal
from backend.database.models import AuthSession, User

router = APIRouter(prefix="/api/auth", tags=["accounts"])
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,40}$")
DEFAULT_ADMIN = ("lang", "lang@123")   # first start only (override with LANG70_ADMIN_USER / LANG70_ADMIN_PASSWORD)


class Credentials(BaseModel):
    username: str = Field(..., min_length=1, max_length=40)
    password: str = Field(..., min_length=1, max_length=200)


class RegisterIn(Credentials):
    display_name: str | None = Field(None, max_length=80)


class PasswordIn(BaseModel):
    current_password: str = Field(..., max_length=200)
    new_password: str = Field(..., max_length=200)


class UserUpdate(BaseModel):
    role: str | None = Field(None, pattern="^(user|admin)$")
    active: bool | None = None
    new_password: str | None = Field(None, max_length=200)


def user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "display_name": u.display_name or u.username, "role": u.role,
            "must_change_password": u.must_change_password, "active": u.active,
            "created_at": u.created_at.isoformat() if u.created_at else None,
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None}


def ensure_admin() -> None:
    """Create the first admin if there is none (LANG70_ADMIN_USER / LANG70_ADMIN_PASSWORD, else lang / lang@123)."""
    with SessionLocal() as db:
        if db.scalar(select(func.count()).select_from(User).where(User.role == "admin")):
            return
        name = os.environ.get("LANG70_ADMIN_USER", DEFAULT_ADMIN[0])
        pwd = os.environ.get("LANG70_ADMIN_PASSWORD", DEFAULT_ADMIN[1])
        existing = db.scalar(select(User).where(User.username == name))
        if existing:
            existing.role = "admin"
        else:
            db.add(User(username=name, display_name="Administrator", password_hash=security.hash_password(pwd),
                        role="admin", must_change_password=False))
        db.commit()


def _start_session(db: Session, user: User, response: Response, request: Request) -> None:
    token, digest = security.new_token()
    db.add(AuthSession(token_hash=digest, user_id=user.id,
                       expires_at=datetime.now(timezone.utc) + timedelta(days=security.SESSION_DAYS)))
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    response.set_cookie(security.COOKIE, token, max_age=security.SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=request.url.scheme == "https", path="/")


@router.post("/register")
def register(body: RegisterIn, request: Request, response: Response, db: Session = DB):
    name = body.username.strip()
    if not USERNAME_RE.match(name):
        raise HTTPException(422, "Username: 3-40 letters, digits, dot, dash or underscore.")
    if problem := security.password_problem(body.password):
        raise HTTPException(422, problem)
    if db.scalar(select(User).where(func.lower(User.username) == name.lower())):
        raise HTTPException(409, "This username is taken.")
    user = User(username=name, display_name=(body.display_name or "").strip() or None,
                password_hash=security.hash_password(body.password), role="user")
    db.add(user)
    db.commit()
    _start_session(db, user, response, request)
    return user_out(user)


@router.post("/login")
def login(body: Credentials, request: Request, response: Response, db: Session = DB):
    key = body.username.strip().lower()
    if wait := security.locked_out(key):
        raise HTTPException(429, f"Too many failed attempts. Try again in {wait} s.")
    user = db.scalar(select(User).where(func.lower(User.username) == key))
    if user is None or not user.active or not security.verify_password(body.password, user.password_hash):
        security.record_failure(key)
        raise HTTPException(401, "Wrong username or password.")
    security.clear_failures(key)
    _start_session(db, user, response, request)
    return user_out(user)


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = DB):
    token = request.cookies.get(security.COOKIE)
    if token and (sess := db.get(AuthSession, security.token_hash(token))):
        db.delete(sess)
        db.commit()
    response.delete_cookie(security.COOKIE, path="/")
    return {"logged_out": True}


_me_calls: list[float] = []
ME_LIMIT_PER_SEC = 20  # a page asks once per load; far more means a runaway client loop


@router.get("/me")
def me(user: User | None = Depends(current_user)):
    # Guard against runaway clients: a 429 (not 401) ends a retry-on-401 loop in an outdated page.
    now = time.time()
    _me_calls[:] = [t for t in _me_calls if now - t < 1.0]
    _me_calls.append(now)
    if len(_me_calls) > ME_LIMIT_PER_SEC:
        raise HTTPException(429, "Too many requests. Reload the page.")
    if user is None:
        raise HTTPException(401, "Not logged in.")
    return user_out(user)


@router.post("/password")
def change_password(body: PasswordIn, user: User = Depends(require_user), db: Session = DB):
    if not security.verify_password(body.current_password, user.password_hash):
        raise HTTPException(401, "Current password is wrong.")
    if problem := security.password_problem(body.new_password):
        raise HTTPException(422, problem)
    if body.new_password == body.current_password:
        raise HTTPException(422, "Choose a password different from the current one.")
    u = db.get(User, user.id)
    u.password_hash = security.hash_password(body.new_password)
    u.must_change_password = False
    db.commit()
    return user_out(u)


# ------------------------------------------------------------------------------------------ admin
@router.get("/users", dependencies=[Depends(require_admin)])
def list_users(db: Session = DB):
    return [user_out(u) for u in db.scalars(select(User).order_by(User.created_at))]


@router.patch("/users/{user_id}")
def update_user(user_id: str, body: UserUpdate, db: Session = DB, admin: User | None = Depends(require_admin)):
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(404, "User not found.")
    if admin is not None and u.id == admin.id and (body.role == "user" or body.active is False):
        raise HTTPException(422, "You cannot remove your own admin access.")
    if body.role is not None:
        u.role = body.role
    if body.active is not None:
        u.active = body.active
        if not body.active:  # log the user out everywhere
            for s in db.scalars(select(AuthSession).where(AuthSession.user_id == u.id)):
                db.delete(s)
    if body.new_password is not None:
        if problem := security.password_problem(body.new_password):
            raise HTTPException(422, problem)
        u.password_hash = security.hash_password(body.new_password)
        u.must_change_password = True
    db.commit()
    return user_out(u)
