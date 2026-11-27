"""Accounts (user / admin login), custom words and search previews."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402
from backend.security import hash_password, verify_password  # noqa: E402


@pytest.fixture()
def anon():
    with TestClient(app) as c:
        yield c


def _login(c, username, password):
    return c.post("/api/auth/login", json={"username": username, "password": password})


def test_password_hashing():
    h = hash_password("s3cret-pass")
    assert h.startswith("pbkdf2_sha256$") and "s3cret-pass" not in h
    assert verify_password("s3cret-pass", h) and not verify_password("wrong", h)


def test_register_login_logout(anon):
    assert anon.get("/api/auth/me").status_code == 401
    assert anon.post("/api/auth/register", json={"username": "x", "password": "longenough1"}).status_code == 422
    assert anon.post("/api/auth/register", json={"username": "alice", "password": "short"}).status_code == 422
    r = anon.post("/api/auth/register", json={"username": "alice", "password": "alice-pass-1"})
    assert r.status_code == 200 and r.json()["role"] == "user"
    assert "lang70_session" in r.headers.get("set-cookie", "") and "HttpOnly" in r.headers["set-cookie"]
    assert anon.get("/api/auth/me").json()["username"] == "alice"
    assert anon.post("/api/auth/register", json={"username": "ALICE", "password": "alice-pass-1"}).status_code == 409
    anon.post("/api/auth/logout")
    assert anon.get("/api/auth/me").status_code == 401
    assert _login(anon, "alice", "nope-nope-1").status_code == 401
    assert _login(anon, "alice", "alice-pass-1").status_code == 200


def test_login_is_required_for_user_features(anon):
    lm = [[[0.1, 0.1, 0.0]] * 75] * 20
    assert anon.post("/api/recognize/landmarks", json={"consent_id": "x", "landmarks": lm}).status_code == 401
    assert anon.post("/api/custom-signs", json={"english": "kite"}).status_code == 401
    assert anon.get("/api/admin/stats").status_code == 401
    # public features stay public
    assert anon.get("/api/glosses").status_code == 200
    assert anon.post("/api/search", json={"query": "hello"}).status_code == 200


def test_first_admin_and_user_management(anon):
    r = _login(anon, "lang", "lang@123")
    assert r.status_code == 200 and r.json()["role"] == "admin"
    assert anon.get("/api/admin/stats").status_code == 200
    users = anon.get("/api/auth/users").json()
    me = next(u for u in users if u["username"] == "lang")
    assert anon.patch(f"/api/auth/users/{me['id']}", json={"role": "user"}).status_code == 422  # not yourself
    assert anon.post("/api/auth/register", json={"username": "bob", "password": "bob-pass-12"}).status_code == 200
    # registering logged the client in as bob: an ordinary user cannot manage users
    assert anon.get("/api/auth/users").status_code == 403
    _login(anon, "lang", "lang@123")
    bob = next(u for u in anon.get("/api/auth/users").json() if u["username"] == "bob")
    assert anon.patch(f"/api/auth/users/{bob['id']}", json={"role": "admin"}).json()["role"] == "admin"
    assert anon.post("/api/auth/password", json={"current_password": "lang@123",
                                                 "new_password": "lang@123"}).status_code == 422


def test_login_lockout(anon):
    anon.post("/api/auth/register", json={"username": "carol", "password": "carol-pass-1"})
    anon.post("/api/auth/logout")
    codes = [_login(anon, "carol", "wrong-pass-0").status_code for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429
    assert _login(anon, "carol", "carol-pass-1").status_code == 429  # still locked even with the right password


def test_custom_word_lifecycle(anon):
    anon.post("/api/auth/register", json={"username": "dave", "password": "dave-pass-12"})
    r = anon.post("/api/custom-signs", json={"english": "Kite flying", "pos": "verb",
                                             "translations": {"hi": "पतंग उड़ाना"}, "show_demo": True})
    assert r.status_code == 200, r.text
    assert r.json()["gloss"] == "KITE_FLYING"
    assert anon.post("/api/custom-signs", json={"english": "kite flying"}).status_code == 409
    assert anon.post("/api/custom-signs", json={"english": "hello"}).status_code == 409   # already a guide sign
    assert "KITE_FLYING" in [g["gloss"] for g in anon.get("/api/glosses").json()]
    hits = anon.post("/api/search", json={"query": "kite"}).json()["results"]
    assert hits and hits[0]["gloss"] == "KITE_FLYING"
    t = anon.post("/api/translate", json={"glosses": ["KITE_FLYING"], "target_language": "hi"}).json()
    assert t["translation"] == "पतंग उड़ाना" and not t["not_in_guide"]
    assert anon.get("/api/custom-signs/KITE_FLYING/demo").status_code == 404   # not recorded yet
    anon.post("/api/auth/logout")
    anon.post("/api/auth/register", json={"username": "erin", "password": "erin-pass-12"})
    assert anon.delete("/api/custom-signs/KITE_FLYING").status_code == 403      # not the creator
    _login(anon, "dave", "dave-pass-12")
    assert anon.delete("/api/custom-signs/KITE_FLYING").status_code == 200
    assert "KITE_FLYING" not in [g["gloss"] for g in anon.get("/api/glosses").json()]


def test_search_results_carry_preview_urls(anon):
    hits = anon.post("/api/search", json={"query": "hello"}).json()["results"]
    clips = [c for h in hits for c in h["clips"]]
    if not clips:
        pytest.skip("no library videos installed")
    assert clips[0]["preview_url"].endswith("/preview")
