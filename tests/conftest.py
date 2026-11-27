import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

# Work on a private copy of data/ so tests never touch the real recordings, models or metadata. This must run
# before any test module imports ml.config (which reads LANG70_DATA_DIR once), so it lives here.
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
_real = ROOT / "data"
_data = Path(_tmp) / "data"
for _sub in ("metadata", "models", "index", "mediapipe_models", "splits"):
    if (_real / _sub).exists():
        shutil.copytree(_real / _sub, _data / _sub, ignore=shutil.ignore_patterns("*.safetensors", "*.bin", "checkpoint-*"))
for _f in ("personal_videos.csv", "personal_train.csv", "custom_signs.csv"):
    if (_data / "metadata" / _f).exists():
        (_data / "metadata" / _f).unlink()  # start the personal-recording test from an empty personal dataset
os.environ["LANG70_DATA_DIR"] = str(_data)
os.environ["LANG70_ADMIN_TOKEN"] = "test-token"

# The general tests use arbitrary glosses (BOOK, WAVE, ...): run them against the full vocabulary.
# tests/test_active_signs.py checks the Sign-guide restriction separately.
os.environ.setdefault("LANG70_ALL_SIGNS", "1")
