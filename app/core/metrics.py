"""Zero-dependency thread-safe Prometheus metrics registry for AsrServe."""

from __future__ import annotations

import threading
from typing import Callable, Optional


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.http_requests_total: int = 0
        self.offline_success_total: int = 0
        self.offline_error_total: int = 0
        self.offline_audio_seconds_total: float = 0.0
        self.offline_inference_seconds_total: float = 0.0
        self.realtime_sessions_started_total: int = 0
        self.realtime_sessions_active: int = 0
        self.realtime_ttft_ms_sum: float = 0.0
        self.realtime_ttft_count: int = 0

    def inc_http_request(self) -> None:
        with self._lock:
            self.http_requests_total += 1

    def record_offline(
        self, *, status: str, audio_duration_sec: float, elapsed_sec: float
    ) -> None:
        with self._lock:
            if status == "success":
                self.offline_success_total += 1
            else:
                self.offline_error_total += 1
            if audio_duration_sec > 0:
                self.offline_audio_seconds_total += float(audio_duration_sec)
            if elapsed_sec > 0:
                self.offline_inference_seconds_total += float(elapsed_sec)

    def realtime_session_start(self) -> None:
        with self._lock:
            self.realtime_sessions_started_total += 1
            self.realtime_sessions_active += 1

    def realtime_session_end(self) -> None:
        with self._lock:
            self.realtime_sessions_active = max(0, self.realtime_sessions_active - 1)

    def record_realtime_ttft_ms(self, ttft_ms: float) -> None:
        if ttft_ms < 0:
            return
        with self._lock:
            self.realtime_ttft_ms_sum += float(ttft_ms)
            self.realtime_ttft_count += 1

    def snapshot(
        self,
        *,
        offline_active: int = 0,
        offline_max: int = 1,
        job_stats: Optional[dict[str, int]] = None,
    ) -> dict[str, object]:
        with self._lock:
            rtf = (
                self.offline_inference_seconds_total / self.offline_audio_seconds_total
                if self.offline_audio_seconds_total > 0
                else 0.0
            )
            avg_ttft = (
                self.realtime_ttft_ms_sum / self.realtime_ttft_count
                if self.realtime_ttft_count > 0
                else 0.0
            )
            return {
                "http_requests_total": self.http_requests_total,
                "offline_success_total": self.offline_success_total,
                "offline_error_total": self.offline_error_total,
                "offline_audio_seconds_total": round(self.offline_audio_seconds_total, 3),
                "offline_inference_seconds_total": round(
                    self.offline_inference_seconds_total, 3
                ),
                "offline_rtf_avg": round(rtf, 4),
                "offline_active_requests": offline_active,
                "offline_max_concurrent": offline_max,
                "realtime_sessions_started_total": self.realtime_sessions_started_total,
                "realtime_sessions_active": self.realtime_sessions_active,
                "realtime_ttft_ms_avg": round(avg_ttft, 2),
                "jobs": job_stats or {},
            }

    def render_prometheus(
        self,
        *,
        offline_active: int = 0,
        offline_max: int = 1,
        job_stats: Optional[dict[str, int]] = None,
    ) -> str:
        snap = self.snapshot(
            offline_active=offline_active,
            offline_max=offline_max,
            job_stats=job_stats,
        )
        jobs: dict[str, int] = snap["jobs"]  # type: ignore[assignment]
        lines = [
            "# HELP asr_http_requests_total Total HTTP requests handled.",
            "# TYPE asr_http_requests_total counter",
            f"asr_http_requests_total {snap['http_requests_total']}",
            "# HELP asr_offline_requests_total Total offline ASR requests by status.",
            "# TYPE asr_offline_requests_total counter",
            f'asr_offline_requests_total{{status="success"}} {snap["offline_success_total"]}',
            f'asr_offline_requests_total{{status="error"}} {snap["offline_error_total"]}',
            "# HELP asr_offline_audio_seconds_total Total offline audio seconds processed.",
            "# TYPE asr_offline_audio_seconds_total counter",
            f"asr_offline_audio_seconds_total {snap['offline_audio_seconds_total']}",
            "# HELP asr_offline_inference_seconds_total Total offline inference wall seconds.",
            "# TYPE asr_offline_inference_seconds_total counter",
            f"asr_offline_inference_seconds_total {snap['offline_inference_seconds_total']}",
            "# HELP asr_offline_rtf_avg Average offline Real-Time Factor (inference/audio).",
            "# TYPE asr_offline_rtf_avg gauge",
            f"asr_offline_rtf_avg {snap['offline_rtf_avg']}",
            "# HELP asr_offline_active_requests Currently running offline ASR requests.",
            "# TYPE asr_offline_active_requests gauge",
            f"asr_offline_active_requests {snap['offline_active_requests']}",
            "# HELP asr_offline_max_concurrent Maximum concurrent offline ASR slots.",
            "# TYPE asr_offline_max_concurrent gauge",
            f"asr_offline_max_concurrent {snap['offline_max_concurrent']}",
            "# HELP asr_realtime_sessions_started_total Total realtime WebSocket sessions started.",
            "# TYPE asr_realtime_sessions_started_total counter",
            f"asr_realtime_sessions_started_total {snap['realtime_sessions_started_total']}",
            "# HELP asr_realtime_sessions_active Active realtime WebSocket sessions.",
            "# TYPE asr_realtime_sessions_active gauge",
            f"asr_realtime_sessions_active {snap['realtime_sessions_active']}",
            "# HELP asr_realtime_ttft_ms_avg Average realtime time-to-first-token in milliseconds.",
            "# TYPE asr_realtime_ttft_ms_avg gauge",
            f"asr_realtime_ttft_ms_avg {snap['realtime_ttft_ms_avg']}",
            "# HELP asr_jobs_count Async offline ASR jobs in SQLite by status.",
            "# TYPE asr_jobs_count gauge",
        ]
        for status_name in ("queued", "processing", "completed", "failed", "cancelled"):
            lines.append(
                f'asr_jobs_count{{status="{status_name}"}} {jobs.get(status_name, 0)}'
            )
        return "\n".join(lines) + "\n"


_metrics = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    return _metrics
