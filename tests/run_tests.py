"""Minimal test runner for machines without pytest: python tests/run_tests.py
(Runs tests/test_core.py. The API tests need pytest + fastapi: `pytest -q`.)"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tests.test_core as core  # noqa: E402

passed = failed = 0
for name in sorted(n for n in dir(core) if n.startswith("test_")):
    try:
        getattr(core, name)()
        passed += 1
        print(f"PASS {name}")
    except Exception:  # noqa: BLE001
        failed += 1
        print(f"FAIL {name}")
        traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
