"""Unit tests for preprocessing, data handling, metrics, translation, search and inference.
Run: pytest -q   (or python tests/run_tests.py when pytest is not installed)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ml import config
from ml.data.dataset import LeakageError, check_no_leakage, restrict_to_train_glosses, signer_disjoint_split
from ml.inference.predict import LiveSmoother
from ml.preprocessing.normalization import augment, interpolate_missing, normalize, resample, to_features
from ml.preprocessing.video import VideoValidationError, validate_video
from ml.training.calibration import TemperatureScaler
from ml.training.metrics import expected_calibration_error, softmax, topk_accuracy
from search.faiss_index import VectorIndex
from search.metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from translation.gloss_dictionary import GlossDictionary


def _clip(T=40, seed=0):
    rng = np.random.default_rng(seed)
    kp = rng.random((T, config.N_KEYPOINTS, 3)).astype(np.float32)
    kp[:, config.LEFT_SHOULDER, :2] = [0.6, 0.4]
    kp[:, config.RIGHT_SHOULDER, :2] = [0.4, 0.4]
    return kp, np.ones((T, config.N_KEYPOINTS), bool)


# ------------------------------------------------------------------ preprocessing
def test_normalisation_removes_position_and_scale():
    kp, mask = _clip()
    moved = kp.copy()
    moved[..., :2] = (moved[..., :2] - 0.5) * 1.7 + 0.5 + 0.1  # zoom and shift the camera
    moved[..., 2] *= 1.7
    assert np.allclose(normalize(kp, mask), normalize(moved, mask), atol=1e-4)


def test_interpolation_fills_missing_frames():
    kp, mask = _clip(T=10)
    kp[3:6, 40] = 0.0
    mask[3:6, 40] = False
    kp[2, 40], kp[6, 40] = 0.2, 0.6
    filled = interpolate_missing(kp, mask)
    assert np.allclose(filled[4, 40], 0.4, atol=1e-5)


def test_feature_shape_and_resampling():
    kp, mask = _clip(T=57)
    f = to_features(kp, mask)
    assert f.shape == (config.NUM_FRAMES, config.FEATURE_DIM) and f.dtype == np.float32
    assert resample(np.arange(10, dtype=np.float32)[:, None], 19)[-1, 0] == 9.0


def test_augmentation_keeps_shape_and_is_random():
    kp, mask = _clip()
    f = to_features(kp, mask)
    rng = np.random.default_rng(0)
    a, b = augment(f, rng), augment(f, rng)
    assert a.shape == f.shape and not np.allclose(a, b)


def test_bad_landmark_shape_rejected():
    try:
        to_features(np.zeros((10, 20, 3)), np.ones((10, 20), bool))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ------------------------------------------------------------------ video validation (NT-5 style limits)
def _write_video(path: Path, frames: int, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for t in range(frames):
        f = np.full((size[1], size[0], 3), 200, np.uint8)
        cv2.circle(f, (50 + t, 100), 20, (0, 0, 255), -1)
        w.write(f)
    w.release()


def test_video_validation():
    with tempfile.TemporaryDirectory() as d:
        ok = Path(d) / "ok.mp4"
        _write_video(ok, 40)
        info = validate_video(ok)
        assert info.frame_count == 40 and abs(info.duration - 1.6) < 0.1
        short = Path(d) / "short.mp4"
        _write_video(short, 3)
        for bad, kwargs in ((short, {}), (ok, {"max_seconds": 1.0}), (Path(d) / "x.txt", {})):
            try:
                validate_video(bad, **kwargs)
            except VideoValidationError:
                continue
            raise AssertionError(f"{bad} should be rejected")


# ------------------------------------------------------------------ data splits and leakage (NT-1)
def _toy_df(n_signers=10, per=6):
    rows = [{"video_id": f"v{s}_{i}", "signer_id": f"S{s}", "group_id": None, "gloss": ["A", "B", "C"][i % 3],
             "local_path": f"/x/v{s}_{i}.mp4"} for s in range(n_signers) for i in range(per)]
    return pd.DataFrame(rows)


def test_signer_disjoint_split_has_no_overlap():
    df = signer_disjoint_split(_toy_df(), 0.2, 0.2, seed=1)
    check_no_leakage(df)
    sets = [set(df.loc[df.split == s, "signer_id"]) for s in ("train", "val", "test")]
    assert all(len(sets[i] & sets[j]) == 0 for i in range(3) for j in range(i + 1, 3))
    assert all(len(s) > 0 for s in sets)


def test_leakage_is_detected():
    df = _toy_df()
    df["split"] = np.where(np.arange(len(df)) % 3 == 0, "test", "train")  # random split: signers shared
    try:
        check_no_leakage(df)
    except LeakageError:
        return
    raise AssertionError("leaky split was not detected")


def test_unseen_glosses_removed_from_eval():
    df = pd.DataFrame({"gloss": ["A", "A", "B", "C"], "split": ["train", "test", "test", "train"]})
    out = restrict_to_train_glosses(df)
    assert set(out["gloss"]) == {"A", "C"}


# ------------------------------------------------------------------ metrics and calibration
def test_topk_and_ece():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.5, 0.4, 0.1]])
    y = np.array([0, 1, 1])
    assert topk_accuracy(probs, y, 1) == 1 / 3
    assert topk_accuracy(probs, y, 2) == 1.0
    perfect = np.eye(3)[[0, 1, 2]]
    assert expected_calibration_error(perfect, np.array([0, 1, 2])) == 0.0


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 2000)
    logits = rng.normal(0, 1, (2000, 5))
    logits[np.arange(2000), y] += 1.0
    logits *= 6  # overconfident model
    before = expected_calibration_error(softmax(logits), y)
    scaler = TemperatureScaler().fit(logits, y)
    after = expected_calibration_error(scaler.transform(logits), y)
    assert scaler.temperature > 1.5 and after < before
    assert (scaler.transform(logits).argmax(1) == softmax(logits).argmax(1)).all()  # accuracy unchanged


# ------------------------------------------------------------------ translation
def test_gloss_translation_rules():
    d = GlossDictionary()
    assert d.to_english(["I", "BOOK", "WANT"]) == "I want a book."
    assert d.to_english(["HOSPITAL", "WHERE"]) == "Where is the hospital?"
    assert d.to_english(["YOU", "NAME", "WHAT"]) == "What is your name?"
    assert d.to_english(["TOMORROW", "I", "SCHOOL", "GO"]) == "Tomorrow, I will go to school."
    r = d.translate_sequence(["I", "XYZ"], "hi")
    assert r["unknown_glosses"] == ["XYZ"] and "word-by-word" in r["method"]
    assert d.word("BOOK", "te") == "పుస్తకం"


# ------------------------------------------------------------------ search
def test_retrieval_metrics_known_values():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b"}
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert recall_at_k(ranked, rel, 4) == 1.0
    assert abs(average_precision(ranked, rel) - (1 + 2 / 3) / 2) < 1e-9
    assert reciprocal_rank(["x", "a"], rel) == 0.5
    assert ndcg_at_k(["a", "b"], rel, 2) == 1.0


def test_vector_index_numpy_backend():
    idx = VectorIndex(3, use_faiss=False)
    idx.add(np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]]), ["a", "b", "c"])
    hits = idx.search(np.array([1, 0, 0]), 2)
    assert [h[0] for h in hits] == ["a", "c"]
    with tempfile.TemporaryDirectory() as d:
        idx.save(d)
        assert VectorIndex.load(d).search(np.array([0, 1, 0]), 1)[0][0] == "b"


def test_text_search_exact_semantic_and_multilingual():
    from search.search import SearchEngine
    seg = pd.DataFrame({"video_id": [f"v{i}" for i in range(6)],
                        "gloss": ["BOOK", "SCHOOL", "TEACHER", "DOG", "CAT", "WATER"],
                        "start_time": 0.0, "end_time": 2.0, "dataset": "T", "signer_id": "S1"})
    eng = SearchEngine(seg)
    assert eng.search_text("book")[0]["gloss"] == "BOOK"
    assert eng.search_text("पानी")[0]["gloss"] == "WATER"           # Hindi
    top = {r["gloss"] for r in eng.search_text("signs related to education")[:3]}
    assert {"SCHOOL", "TEACHER"} <= top
    assert eng.search_text("") == []


# ------------------------------------------------------------------ inference
def test_logreg_bundle_and_abstention():
    import json
    from ml.data.dataset import LabelMap
    from ml.inference.predict import Recognizer
    from ml.models.sklearn_baseline import PooledLogReg

    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (60, config.NUM_FRAMES, config.FEATURE_DIM)).astype(np.float32)
    y = np.repeat([0, 1, 2], 20)
    X[y == 1] += 1.5
    X[y == 2] -= 1.5
    m = PooledLogReg().fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "model.joblib")
        LabelMap(["A", "B", "C"]).save(Path(d) / "labels.json")
        TemperatureScaler(1.0).save(Path(d) / "temperature.json")
        (Path(d) / "config.json").write_text(json.dumps({"model": "logreg", "n_classes": 3}))
        rec = Recognizer(d)
        r = rec.predict_features(X[25])
        assert r["gloss"] == "B" and len(r["top_k"]) == 3 and not r["abstained"]
        rec.threshold = 1.01
        assert rec.predict_features(X[25])["abstained"]
        assert rec.embed(X[:2]).shape[0] == 2


def test_live_smoothing_majority():
    s = LiveSmoother(size=5)
    for g in ["BOOK", "BOOK", "READ", "BOOK", "BOOK"]:
        out = s.update(g, 0.8)
    assert out["gloss"] == "BOOK" and out["stable"] and out["votes"] == 4
    one_glitch = s.update("X", 0.1, abstained=True)
    assert one_glitch["gloss"] == "BOOK" and one_glitch["stable"]  # a single "not sure" window is tolerated
    for _ in range(2):
        out = s.update("X", 0.1, abstained=True)
    assert not out["stable"]  # signer left the camera: the old sign is no longer shown
    for _ in range(3):
        out = s.update("X", 0.1, abstained=True)
    assert out["gloss"] is None and out["votes"] == 0 and out["window"] == 5


def test_translation_grammar_rules():
    from translation.gloss_dictionary import GlossDictionary

    d = GlossDictionary()
    cases = {
        "DOG FOOD EAT": "The dog eats food.",
        "MOTHER WATER WANT": "Mother wants water.",
        "HELLO THANK_YOU": "Hello, thank you.",
        "DOG GOOD": "The dog is good.",
        "I HAPPY": "I am happy.",
        "YOU WHERE": "Where are you?",
        "I SCHOOL GO WANT": "I want to go to school.",
        "I WATER WANT NO": "I do not want water.",
        "DOCTOR GO WHERE": "Where does the doctor go?",
        "I BOOK RED WANT": "I want a red book.",
        "I FRIEND HOUSE GO": "I go to my friend's house.",
        "TOMORROW I SCHOOL GO NO": "Tomorrow, I will not go to school.",
        # INCLUDE vocabulary: more pronouns, past tense, weekdays, question greetings, people as subjects
        "HE BOOK WANT": "He wants a book.",
        "THEY HAPPY": "They are happy.",
        "SHE TEACHER": "She is a teacher.",
        "YESTERDAY I SCHOOL GO": "Yesterday, I went to school.",
        "YESTERDAY I FOOD EAT NO": "Yesterday, I did not eat food.",
        "MONDAY I OFFICE GO": "On Monday, I go to the office.",
        "HELLO HOW_ARE_YOU": "Hello, how are you?",
        "HE NAME WHAT": "What is his name?",
        "GIRL SCHOOL GO": "The girl goes to school.",
        "YESTERDAY YOU GO WHERE": "Where did you go yesterday?",
    }
    for glosses, expected in cases.items():
        assert d.to_english(glosses.split()) == expected, glosses


def test_chrf_metric():
    from translation.metrics import chrf, exact_match

    assert chrf(["I want a book."], ["I want a book."]) == 100.0
    assert 0 < chrf(["I want book"], ["I want a book."]) < 100
    assert exact_match(["Hello, thank you."], ["hello thank you."]) == 1.0


def test_include_split_matching(tmp_path):
    """Official INCLUDE split (Hugging Face layout) matches by gloss folder + file name, so the same camera file
    name in two different glosses keeps its own split."""
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location("prep", config.ROOT / "scripts" / "prepare_dataset.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    assert prep.match_key("Greetings/48. Hello/MVI_0001.MOV") == "HELLO/mvi_0001.mov"
    assert prep.match_key("INCLUDE/Greetings/48. Hello/MVI_0001.MOV") == prep.match_key("Greetings/48. Hello/mvi_0001.mov")
    rows = [("Greetings/48. Hello/MVI_0001.MOV", True), ("Greetings/49. Thank you/MVI_0001.MOV", False)]
    for split, (path, i50) in zip(("train", "validation"), rows):
        pd.DataFrame({"video_path": [path], "include_50": [i50]}).to_csv(tmp_path / f"{split}-0.csv", index=False)
    t = prep.load_split_table([str(tmp_path / "train-0.csv"), str(tmp_path / "validation-0.csv")])
    assert dict(zip(t["_key"], t["split"])) == {"HELLO/mvi_0001.mov": "train", "THANK_YOU/mvi_0001.mov": "val"}
