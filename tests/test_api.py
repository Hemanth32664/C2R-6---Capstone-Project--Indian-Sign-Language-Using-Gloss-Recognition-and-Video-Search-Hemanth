"""API tests with FastAPI's TestClient (needs: pip install fastapi httpx sqlalchemy).

Uses a temporary SQLite database. Requires a trained model bundle and videos.csv
(run `python scripts/run_all.py` once, which creates them from synthetic data).
"""
from __future__ import annotations

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

# The private data copy, test database and admin token are set up in tests/conftest.py (before any module
# imports ml.config), so no test file can write to the real data/ folder, whatever order files run in.

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402
from ml import config  # noqa: E402


@pytest.fixture(scope="module")
def client():
    """Logged in as an ordinary user (recognition and recording need a login; admin actions do not apply)."""
    with TestClient(app) as c:
        r = c.post("/api/auth/register", json={"username": "tester", "password": "test-pass-123"})
        assert r.status_code == 200, r.text
        yield c


def _consent(client, **kw):
    r = client.post("/api/consent", json={"purpose": "recognition", "agreed": True, **kw})
    assert r.status_code == 200, r.text
    return r.json()["consent_id"]


def _landmarks(T=40):
    rng = np.random.default_rng(0)
    return rng.random((T, config.N_KEYPOINTS, 3)).round(4).tolist()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and "recognizer" in r.json()


def test_consent_required_for_upload(client):  # NT-3
    r = client.post("/api/recognize/landmarks", json={"consent_id": "nope", "landmarks": _landmarks()})
    assert r.status_code == 403
    r = client.post("/api/consent", json={"purpose": "recognition", "agreed": False})
    assert r.status_code == 400


def test_recognize_landmarks_and_review_flow(client):
    cid = _consent(client)
    r = client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": _landmarks()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"gloss", "confidence", "top_k", "abstained", "translations", "prediction_id"} <= body.keys()
    assert client.get("/api/review/queue").status_code == 403  # logged in, but not an admin
    rv = client.post(f"/api/review/{body['prediction_id']}", headers={"X-Admin-Token": "test-token"},
                     json={"action": "correct", "corrected_gloss": "book", "reviewer": "t"})
    assert rv.status_code == 200 and rv.json()["status"] == "corrected"
    csv = client.get("/api/review/export", headers={"X-Admin-Token": "test-token"}).text
    assert "BOOK" in csv
    w = client.delete(f"/api/consent/{cid}")
    assert w.status_code == 200 and w.json()["deleted_predictions"] >= 1


def test_no_person_is_never_a_confident_answer(client):  # NT-4
    """All 75 points on one spot (no body) used to normalise into garbage with 100% confidence."""
    cid = _consent(client)
    frozen = [[[0.5, 0.5, 0.0]] * config.N_KEYPOINTS] * 40
    body = client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": frozen}).json()
    assert body["abstained"] is True and body["body_visibility_rate"] == 0.0
    assert "No person" in body["message"]
    zeros = [[[0.0, 0.0, 0.0]] * config.N_KEYPOINTS] * 40
    assert client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": zeros}).json()["abstained"] is True


def test_bad_landmark_shape(client):
    cid = _consent(client)
    r = client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": [[[0.0, 0.0, 0.0]] * 10] * 5})
    assert r.status_code == 422


def test_translate_and_search(client):
    r = client.post("/api/translate", json={"glosses": ["I", "BOOK", "WANT"], "target_language": "en"})
    assert r.status_code == 200 and r.json()["translation"] == "I want a book."
    assert client.post("/api/translate", json={"glosses": ["I"], "target_language": "fr"}).status_code == 422
    import pandas as pd

    lib = pd.read_csv(config.METADATA_DIR / "videos.csv")
    gloss = str(lib["gloss"].value_counts().index[0])  # a sign that is in the installed library
    word = gloss.replace("_", " ").lower()
    s = client.post("/api/search", json={"query": word, "top_k": 5})
    assert s.status_code == 200 and s.json()["results"][0]["gloss"] == gloss
    assert client.get(f"/api/glosses/{gloss}").status_code == 200
    stats = client.get("/api/admin/stats", headers={"X-Admin-Token": "test-token"})
    assert stats.status_code == 200 and stats.json()["usage"]["searches"] >= 1


def test_upload_wrong_type_rejected(client):
    cid = _consent(client)
    r = client.post("/api/recognize", data={"consent_id": cid}, files={"video": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_recognize_uploaded_video_end_to_end(client, tmp_path):
    """Real upload path: consent -> save -> validate -> MediaPipe -> model -> DB. A video without a person
    must come back abstained (hands not visible), never as a confident answer."""
    import cv2

    path = tmp_path / "blank.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for t in range(30):
        w.write(np.full((240, 320, 3), 100 + t, np.uint8))
    w.release()
    cid = _consent(client)
    with path.open("rb") as f:
        r = client.post("/api/recognize", data={"consent_id": cid}, files={"video": ("blank.mp4", f, "video/mp4")})
    if r.status_code == 503:
        pytest.skip(f"MediaPipe not available here: {r.json()['detail']}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["abstained"] is True and body["hand_detection_rate"] == 0.0
    assert body["stored"] == {"video": False, "landmarks": False}  # consent did not allow storage


def test_personal_record_train_and_recognize(client):
    """Real-world mode: record landmark samples -> train a personal model -> it becomes active -> recognize."""
    import time

    from ml import config as cfg

    cid = client.post("/api/consent", json={"purpose": "research", "agreed": True, "store_landmarks": True}).json()["consent_id"]
    no_store = _consent(client)
    rng = np.random.default_rng(1)
    base = {"WAVE": rng.random((cfg.N_KEYPOINTS, 3)), "POINT": rng.random((cfg.N_KEYPOINTS, 3))}

    def sample(g):
        t = np.linspace(0, 1, 40)[:, None, None]
        motion = np.sin(2 * np.pi * t * (1 if g == "WAVE" else 3)) * 0.05
        return (base[g][None] + motion + rng.normal(0, 0.01, (40, cfg.N_KEYPOINTS, 3))).round(4).tolist()

    r = client.post("/api/dataset/sample", json={"consent_id": no_store, "signer": "t", "gloss": "WAVE", "landmarks": sample("WAVE")})
    assert r.status_code == 403  # landmark storage not consented
    for g in ("WAVE", "POINT"):
        for _ in range(6):
            r = client.post("/api/dataset/sample", json={"consent_id": cid, "signer": "tester", "gloss": g, "landmarks": sample(g)})
            assert r.status_code == 200, r.text
    summary = client.get("/api/dataset/summary").json()
    assert summary["ready_to_train"] and summary["glosses"]["WAVE"] >= 6
    assert client.post("/api/train", json={"model": "logreg"}).status_code == 403
    r = client.post("/api/train", headers={"X-Admin-Token": "test-token"}, json={"model": "logreg"})
    assert r.status_code == 200, r.text
    for _ in range(60):
        st = client.get("/api/train/status").json()
        if st["state"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert st["state"] == "done", st
    assert "personal_logreg" in client.get("/api/health").json()["recognizer"]
    out = client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": sample("POINT")}).json()
    assert out["gloss"] == "POINT"
    _cleanup_personal()


def _cleanup_personal():
    """Remove what the personal-mode test created so the project data is unchanged."""
    import shutil

    from backend.api.deps import get_service
    from ml import config as cfg

    (cfg.METADATA_DIR / "personal_videos.csv").unlink(missing_ok=True)
    for d in (cfg.MODELS_DIR / "personal_logreg", cfg.DATA_DIR / "personal", cfg.PROCESSED_DIR / "personal"):
        shutil.rmtree(d, ignore_errors=True)
    get_service().reload(None)


def test_live_windows_do_not_flood_review_queue(client):
    """Live camera windows (with a session_id) are not queued for review; a one-off landmark request still is."""
    cid = _consent(client)
    headers = {"X-Admin-Token": "test-token"}
    before = len(client.get("/api/review/queue", headers=headers).json())
    for _ in range(5):
        r = client.post("/api/recognize/landmarks", json={"consent_id": cid, "landmarks": _landmarks(), "session_id": "s1"})
        assert r.status_code == 200
        w = r.json()["window_result"]
        assert {"hand_detection_rate", "body_visibility_rate", "active_mass"} <= w.keys()
    assert len(client.get("/api/review/queue", headers=headers).json()) == before
