"""In-memory request telemetry (count, errors, latency percentiles per endpoint)."""
from __future__ import annotations

import threading
from collections import defaultdict, deque

import numpy as np


class Telemetry:
    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self._lat: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._count: dict[str, int] = defaultdict(int)
        self._errors: dict[str, int] = defaultdict(int)

    def record(self, route: str, latency_ms: float, status: int) -> None:
        with self._lock:
            self._count[route] += 1
            self._lat[route].append(latency_ms)
            if status >= 500:
                self._errors[route] += 1

    def snapshot(self) -> dict:
        with self._lock:
            out = {}
            for route, lat in self._lat.items():
                arr = np.array(lat) if lat else np.zeros(1)
                out[route] = {"requests": self._count[route], "server_errors": self._errors[route],
                              "p50_ms": round(float(np.percentile(arr, 50)), 1),
                              "p95_ms": round(float(np.percentile(arr, 95)), 1)}
            return out


telemetry = Telemetry()
