"""In-process application metrics (suitable for lab demos, not production monitoring)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class MetricsStore:
    """Thread-safe counters for predict traffic and latency."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _started_at: float = field(default_factory=time.monotonic)
    predict_requests_total: int = 0
    predict_errors_total: int = 0
    predict_latency_ms_sum: float = 0.0

    def record_predict_success(self, latency_ms: float) -> None:
        with self._lock:
            self.predict_requests_total += 1
            self.predict_latency_ms_sum += latency_ms

    def record_predict_error(self) -> None:
        with self._lock:
            self.predict_errors_total += 1

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            total = self.predict_requests_total
            avg = self.predict_latency_ms_sum / total if total else 0.0
            uptime = time.monotonic() - self._started_at
            return {
                "predict_requests_total": total,
                "predict_errors_total": self.predict_errors_total,
                "predict_latency_ms_sum": self.predict_latency_ms_sum,
                "predict_latency_ms_avg": avg,
                "uptime_seconds": uptime,
            }


metrics_store = MetricsStore()
