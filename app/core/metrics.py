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
        # Translation metrics
        self.translation_success_total: int = 0
        self.translation_error_total: int = 0
        self.translation_latency_ms_sum: float = 0.0
        self.translation_chars_total: int = 0
        # TTS metrics
        self.tts_success_total: int = 0
        self.tts_error_total: int = 0
        self.tts_active_requests: int = 0
        self.tts_ttfa_ms_sum: float = 0.0
        self.tts_ttfa_count: int = 0
        self.tts_chars_total: int = 0
        # Voice extraction metrics
        self.voice_extract_total: int = 0
        # Jev decision metrics
        self.jev_success_total: int = 0
        self.jev_error_total: int = 0
        self.jev_latency_ms_sum: float = 0.0
        # Intelligent monitoring metrics
        self.monitor_analyze_total: int = 0
        self.monitor_alerts_total: int = 0
        self.monitor_keyword_hits_total: int = 0
        self.monitor_webhooks_delivered_total: int = 0
        self.monitor_webhooks_failed_total: int = 0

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

    def record_translation(
        self, *, status: str, elapsed_ms: float, chars: int = 0
    ) -> None:
        with self._lock:
            if status == "success":
                self.translation_success_total += 1
            else:
                self.translation_error_total += 1
            if elapsed_ms > 0:
                self.translation_latency_ms_sum += float(elapsed_ms)
            if chars > 0:
                self.translation_chars_total += int(chars)

    def tts_request_start(self) -> None:
        with self._lock:
            self.tts_active_requests += 1

    def tts_request_end(
        self,
        *,
        status: str,
        ttfa_ms: Optional[float] = None,
        chars: int = 0,
    ) -> None:
        with self._lock:
            self.tts_active_requests = max(0, self.tts_active_requests - 1)
            if status == "success":
                self.tts_success_total += 1
            else:
                self.tts_error_total += 1
            if ttfa_ms is not None and ttfa_ms >= 0:
                self.tts_ttfa_ms_sum += float(ttfa_ms)
                self.tts_ttfa_count += 1
            if chars > 0:
                self.tts_chars_total += int(chars)

    def inc_voice_extract(self) -> None:
        with self._lock:
            self.voice_extract_total += 1

    def record_jev(self, *, status: str, elapsed_ms: float) -> None:
        with self._lock:
            if status == "success":
                self.jev_success_total += 1
            else:
                self.jev_error_total += 1
            if elapsed_ms > 0:
                self.jev_latency_ms_sum += float(elapsed_ms)

    def inc_monitor_analyze(self) -> None:
        with self._lock:
            self.monitor_analyze_total += 1

    def inc_monitor_alert(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self.monitor_alerts_total += int(count)

    def inc_monitor_keyword_hits(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self.monitor_keyword_hits_total += int(count)

    def record_monitor_webhook(self, *, delivered: bool) -> None:
        with self._lock:
            if delivered:
                self.monitor_webhooks_delivered_total += 1
            else:
                self.monitor_webhooks_failed_total += 1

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
            mt_total = self.translation_success_total + self.translation_error_total
            avg_mt_ms = (
                self.translation_latency_ms_sum / mt_total if mt_total > 0 else 0.0
            )
            avg_tts_ttfa = (
                self.tts_ttfa_ms_sum / self.tts_ttfa_count
                if self.tts_ttfa_count > 0
                else 0.0
            )
            jev_total = self.jev_success_total + self.jev_error_total
            avg_jev_ms = (
                self.jev_latency_ms_sum / jev_total if jev_total > 0 else 0.0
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
                "translation_success_total": self.translation_success_total,
                "translation_error_total": self.translation_error_total,
                "translation_latency_ms_avg": round(avg_mt_ms, 2),
                "translation_chars_total": self.translation_chars_total,
                "tts_success_total": self.tts_success_total,
                "tts_error_total": self.tts_error_total,
                "tts_active_requests": self.tts_active_requests,
                "tts_ttfa_ms_avg": round(avg_tts_ttfa, 2),
                "tts_chars_total": self.tts_chars_total,
                "voice_extract_total": self.voice_extract_total,
                "jev_success_total": self.jev_success_total,
                "jev_error_total": self.jev_error_total,
                "jev_latency_ms_avg": round(avg_jev_ms, 2),
                "monitor_analyze_total": self.monitor_analyze_total,
                "monitor_alerts_total": self.monitor_alerts_total,
                "monitor_keyword_hits_total": self.monitor_keyword_hits_total,
                "monitor_webhooks_delivered_total": self.monitor_webhooks_delivered_total,
                "monitor_webhooks_failed_total": self.monitor_webhooks_failed_total,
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
        lines.extend(
            [
                "# HELP asr_translation_requests_total Total translation requests by status.",
                "# TYPE asr_translation_requests_total counter",
                f'asr_translation_requests_total{{status="success"}} {snap["translation_success_total"]}',
                f'asr_translation_requests_total{{status="error"}} {snap["translation_error_total"]}',
                "# HELP asr_translation_latency_ms_avg Average translation latency in ms.",
                "# TYPE asr_translation_latency_ms_avg gauge",
                f"asr_translation_latency_ms_avg {snap['translation_latency_ms_avg']}",
                "# HELP asr_tts_requests_total Total TTS synthesis requests by status.",
                "# TYPE asr_tts_requests_total counter",
                f'asr_tts_requests_total{{status="success"}} {snap["tts_success_total"]}',
                f'asr_tts_requests_total{{status="error"}} {snap["tts_error_total"]}',
                "# HELP asr_tts_active_requests Currently running TTS requests.",
                "# TYPE asr_tts_active_requests gauge",
                f"asr_tts_active_requests {snap['tts_active_requests']}",
                "# HELP asr_tts_ttfa_ms_avg Average TTS time-to-first-audio in ms.",
                "# TYPE asr_tts_ttfa_ms_avg gauge",
                f"asr_tts_ttfa_ms_avg {snap['tts_ttfa_ms_avg']}",
                "# HELP asr_voice_extract_total Total dialogue voice extraction calls.",
                "# TYPE asr_voice_extract_total counter",
                f"asr_voice_extract_total {snap['voice_extract_total']}",
                "# HELP asr_jev_requests_total Total Jev audio decision requests by status.",
                "# TYPE asr_jev_requests_total counter",
                f'asr_jev_requests_total{{status="success"}} {snap["jev_success_total"]}',
                f'asr_jev_requests_total{{status="error"}} {snap["jev_error_total"]}',
                "# HELP asr_jev_latency_ms_avg Average Jev decision latency in ms.",
                "# TYPE asr_jev_latency_ms_avg gauge",
                f"asr_jev_latency_ms_avg {snap['jev_latency_ms_avg']}",
                "# HELP asr_monitor_analyze_total Total offline/standalone monitor analyses.",
                "# TYPE asr_monitor_analyze_total counter",
                f"asr_monitor_analyze_total {snap['monitor_analyze_total']}",
                "# HELP asr_monitor_alerts_total Total triggered monitoring risk alerts.",
                "# TYPE asr_monitor_alerts_total counter",
                f"asr_monitor_alerts_total {snap['monitor_alerts_total']}",
                "# HELP asr_monitor_keyword_hits_total Total sensitive keyword hits detected.",
                "# TYPE asr_monitor_keyword_hits_total counter",
                f"asr_monitor_keyword_hits_total {snap['monitor_keyword_hits_total']}",
                "# HELP asr_monitor_webhooks_total Total alert webhook dispatch outcomes.",
                "# TYPE asr_monitor_webhooks_total counter",
                f'asr_monitor_webhooks_total{{status="delivered"}} {snap["monitor_webhooks_delivered_total"]}',
                f'asr_monitor_webhooks_total{{status="failed"}} {snap["monitor_webhooks_failed_total"]}',
            ]
        )
        return "\n".join(lines) + "\n"


_metrics = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    return _metrics
