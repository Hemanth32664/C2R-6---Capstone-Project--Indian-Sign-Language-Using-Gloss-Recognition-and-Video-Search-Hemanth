"""The app is limited to the Sign-guide signs (data/metadata/active_signs.txt)."""
from __future__ import annotations

import numpy as np
import pytest

from ml import config

GUIDE = {"YES", "NO", "GOOD", "BYE", "STOP", "WATER", "SORRY", "THANK_YOU", "HELLO", "NAMASTE", "GOOD_MORNING",
         "GOOD_NIGHT", "HOW_ARE_YOU", "WHAT_ARE_YOU_DOING"}


@pytest.fixture
def restricted(monkeypatch):
    monkeypatch.delenv("LANG70_ALL_SIGNS", raising=False)
    return config.active_signs()


def test_active_list_matches_sign_guide(restricted):
    assert restricted == GUIDE
    guide_js = (config.ROOT / "frontend" / "src" / "signGuides.js").read_text()
    for g in GUIDE:
        assert f'gloss: "{g}"' in guide_js, f"{g} missing from the Sign guide"


def test_all_guide_signs_have_translations_and_animations(restricted):
    from translation.gloss_dictionary import GlossDictionary
    d = GlossDictionary()
    for g in GUIDE:
        assert g in d, g
        assert (config.ROOT / "frontend" / "public" / "assets" / "signs" / "anim" / f"{g.lower()}.mp4").exists(), g


def test_all_signs_switch(monkeypatch):
    monkeypatch.setenv("LANG70_ALL_SIGNS", "1")
    assert config.active_signs() is None


def test_recognizer_only_answers_with_guide_signs(restricted):
    from ml.inference.predict import Recognizer
    bundles = [p.parent for p in config.MODELS_DIR.glob("*/config.json") if p.parent.name != "gloss2text"]
    if not bundles:
        pytest.skip("no trained model")
    rec = Recognizer(bundles[0])
    rng = np.random.default_rng(0)
    for _ in range(5):
        r = rec.predict_features(rng.standard_normal((config.NUM_FRAMES, config.FEATURE_DIM)).astype(np.float32))
        overlap = set(rec.labels.glosses) & GUIDE
        if overlap and len(overlap) < len(rec.labels):
            assert r["gloss"] in GUIDE and all(g in GUIDE for g, _ in r["top_k"])
            if r["active_mass"] < config.MIN_ACTIVE_MASS:
                assert r["abstained"]


def test_drop_lower_body_flag_ignores_legs(tmp_path):
    """A bundle with drop_lower_body gives the same answer whatever the (off-screen) legs do."""
    import json
    import shutil

    src = config.MODELS_DIR / "logreg_official"
    if not (src / "config.json").exists():
        pytest.skip("no logreg bundle")
    dst = tmp_path / "logreg_webcam"
    shutil.copytree(src, dst)
    cfg = json.loads((dst / "config.json").read_text())
    cfg["drop_lower_body"] = True
    (dst / "config.json").write_text(json.dumps(cfg))
    from ml.inference.predict import Recognizer
    rec = Recognizer(dst)
    rng = np.random.default_rng(1)
    kp = rng.random((40, config.N_KEYPOINTS, 3)).astype(np.float32)
    mask = np.ones(kp.shape[:2], dtype=bool)
    legs_moved = kp.copy()
    legs_moved[:, 23:33] = rng.random((40, 10, 3))
    np.testing.assert_allclose(rec.features(kp, mask), rec.features(legs_moved, mask))


def test_recording_variants_keep_shape_and_drop_legs():
    from ml.preprocessing.normalization import to_features
    from ml.preprocessing.webcam_views import recording_variant
    rng = np.random.default_rng(0)
    kp = rng.random((75, config.N_KEYPOINTS, 3)).astype(np.float32)
    mask = np.ones(kp.shape[:2], dtype=bool)
    for _ in range(20):
        k, m = recording_variant(kp, mask, rng)
        assert k.shape[1:] == kp.shape[1:] and 55 <= len(k) <= 95
        assert not m[:, 23:33].any() and not k[:, 23:33].any()
        assert to_features(k, m).shape == (config.NUM_FRAMES, config.FEATURE_DIM)
