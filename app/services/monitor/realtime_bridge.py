"""Non-blocking realtime monitoring bridge for WS /v1/stream and WS /v1/pipeline/stream."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from app.core.config import settings
from app.core.metrics import get_metrics
from app.services.jev import DEFAULT_REALTIME_PRESETS, get_jev_service

from .acoustic import extract_acoustic_features
from .fusion import evaluate_risk, review_with_llm, risk_level_meets_threshold

logger = logging.getLogger(__name__)


class RealtimeMonitorBridge:
    """Per-WebSocket session monitor state: incremental keyword scan + rolling PCM16 Jev window."""

    def __init__(
        self,
        *,
        monitor_service: Any,
        session_id: str,
        tenant: str = "default",
        enable_keywords: bool = True,
        enable_pinyin: bool = True,
        enable_jev: bool = True,
        strict_jev: bool = False,
        enable_llm_review: bool = False,
        jev_presets: Optional[list[str]] = None,
        jev_interval_sec: float = 4.0,
        alert_threshold: str = "medium",
        webhook_url: Optional[str] = None,
        keyword_categories: Optional[list[str]] = None,
        cooldown_sec: Optional[float] = None,
        sample_rate: int = 16000,
        max_buffer_sec: float = 12.0,
    ) -> None:
        self._monitor = monitor_service
        self.session_id = session_id
        self.tenant = tenant
        self.enable_keywords = enable_keywords
        self.enable_pinyin = enable_pinyin
        self.enable_jev = enable_jev
        self.strict_jev = strict_jev
        self.enable_llm_review = enable_llm_review
        self.jev_presets = list(jev_presets or DEFAULT_REALTIME_PRESETS)
        self.jev_interval_sec = max(1.0, float(jev_interval_sec))
        self.alert_threshold = alert_threshold
        self.webhook_url = webhook_url
        self.keyword_categories = (
            set(keyword_categories) if keyword_categories else None
        )
        self.cooldown_sec = (
            float(cooldown_sec)
            if cooldown_sec is not None
            else float(settings.MONITOR_ALERT_COOLDOWN_SECONDS)
        )
        self.sample_rate = sample_rate
        self._max_buffer_bytes = int(sample_rate * 2 * max_buffer_sec)

        self._pcm_buffer = bytearray()
        self._bytes_since_eval = 0
        self._total_audio_bytes = 0
        self._utterance_text = ""
        self._seen_hit_keys: set[tuple[str, str, int]] = set()
        self._pending_hits: list[dict[str, Any]] = []
        self._last_alert_ts_by_key: dict[str, float] = {}
        self.jev_degraded = False

    @property
    def total_audio_sec(self) -> float:
        return float(self._total_audio_bytes) / float(self.sample_rate * 2)

    def feed_audio(self, pcm_bytes: bytes) -> bool:
        """Append PCM16 bytes to rolling ring buffer. Returns True when a periodic window is ready."""
        if not pcm_bytes:
            return False
        self._pcm_buffer.extend(pcm_bytes)
        self._total_audio_bytes += len(pcm_bytes)
        self._bytes_since_eval += len(pcm_bytes)
        if len(self._pcm_buffer) > self._max_buffer_bytes:
            excess = len(self._pcm_buffer) - self._max_buffer_bytes
            del self._pcm_buffer[:excess]
        interval_bytes = int(self.sample_rate * 2 * self.jev_interval_sec)
        if self._bytes_since_eval >= interval_bytes:
            self._bytes_since_eval = 0
            return True
        return False

    def snapshot_audio_window(self, max_sec: float = 8.0) -> tuple[bytes, float, float]:
        """Return (pcm_bytes, start_sec, end_sec) for the most recent audio window."""
        end_sec = self.total_audio_sec
        max_bytes = int(self.sample_rate * 2 * max_sec)
        data = bytes(self._pcm_buffer[-max_bytes:]) if self._pcm_buffer else b""
        dur = float(len(data)) / float(self.sample_rate * 2)
        start_sec = max(0.0, end_sec - dur)
        return data, round(start_sec, 3), round(end_sec, 3)

    def scan_delta(self, delta_text: str) -> list[dict[str, Any]]:
        """Incrementally scan streaming ASR delta text and return newly discovered keyword hits."""
        if not delta_text or not self.enable_keywords:
            return []
        self._utterance_text += delta_text
        return self._scan_current_utterance()

    def finalize_utterance(self, final_text: str) -> tuple[list[dict[str, Any]], str]:
        """Finalize an utterance, capture any missed hits, and reset utterance buffer."""
        effective = final_text or self._utterance_text
        new_hits: list[dict[str, Any]] = []
        if effective and self.enable_keywords:
            self._utterance_text = effective
            new_hits = self._scan_current_utterance()
        excerpt = self._utterance_text
        self._utterance_text = ""
        self._seen_hit_keys.clear()
        return new_hits, excerpt

    def _scan_current_utterance(self) -> list[dict[str, Any]]:
        hits = self._monitor.scan_text(
            self._utterance_text,
            categories=self.keyword_categories,
            enable_pinyin=self.enable_pinyin,
        )
        new_hits: list[dict[str, Any]] = []
        for hit in hits:
            # Bucket position by start_pos so repeated delta extensions don't re-emit the same hit
            key = (hit["word"], hit["category"], int(hit["start_pos"]))
            if key in self._seen_hit_keys:
                continue
            self._seen_hit_keys.add(key)
            hit_with_ts = dict(hit)
            hit_with_ts["timestamp_sec"] = round(self.total_audio_sec, 3)
            new_hits.append(hit_with_ts)
        if new_hits:
            self._pending_hits.extend(new_hits)
            get_metrics().inc_monitor_keyword_hits(len(new_hits))
        return new_hits

    def _should_emit_alert(self, risk_level: str, categories: list[str]) -> bool:
        if not risk_level_meets_threshold(risk_level, self.alert_threshold):
            return False
        now = time.monotonic()
        dedup_key = f"{risk_level}:{','.join(sorted(categories[:3]))}"
        last_ts = self._last_alert_ts_by_key.get(dedup_key)
        # Always let critical alerts through after shorter cooldown (min 3s)
        effective_cooldown = (
            min(self.cooldown_sec, 3.0) if risk_level == "critical" else self.cooldown_sec
        )
        if last_ts is not None and (now - last_ts) < effective_cooldown:
            return False
        self._last_alert_ts_by_key[dedup_key] = now
        return True

    async def evaluate_window(
        self,
        *,
        pcm_bytes: Optional[bytes] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        transcript_excerpt: str = "",
        extra_hits: Optional[list[dict[str, Any]]] = None,
        trigger: str = "periodic",
    ) -> list[dict[str, Any]]:
        """Evaluate acoustic features + optional Jev + fusion and return WS monitor events."""
        if pcm_bytes is None:
            pcm_bytes, start_sec, end_sec = self.snapshot_audio_window()
        else:
            if end_sec is None:
                end_sec = round(self.total_audio_sec, 3)
            if start_sec is None:
                dur = float(len(pcm_bytes)) / float(self.sample_rate * 2)
                start_sec = round(max(0.0, end_sec - dur), 3)

        hits = list(self._pending_hits)
        self._pending_hits.clear()
        if extra_hits:
            hits.extend(extra_hits)

        excerpt = transcript_excerpt or self._utterance_text
        acoustic = extract_acoustic_features(
            pcm_bytes, self.sample_rate, text=excerpt
        )

        jev_results: dict[str, Any] = {}
        events: list[dict[str, Any]] = []

        if self.enable_jev and len(pcm_bytes) >= self.sample_rate:  # >= 0.5s audio
            jev_service = get_jev_service()
            if jev_service.is_configured:
                try:
                    resp = await jev_service.decide_pcm(
                        pcm_bytes=pcm_bytes,
                        sample_rate=self.sample_rate,
                        presets=self.jev_presets,
                    )
                    jev_results = resp.get("results") or {}
                except Exception as exc:
                    if self.strict_jev:
                        raise
                    self.jev_degraded = True
                    logger.warning(
                        "Realtime Jev degraded for session %s: %s",
                        self.session_id,
                        exc,
                    )
            else:
                if self.strict_jev:
                    raise RuntimeError(
                        "Jev service is not configured but strict_jev=true"
                    )
                self.jev_degraded = True

        assessment = evaluate_risk(
            keyword_hits=hits,
            jev_results=jev_results,
            acoustic_features=acoustic,
            text=excerpt,
        )

        llm_review: Optional[dict[str, Any]] = None
        if self.enable_llm_review and risk_level_meets_threshold(
            assessment["risk_level"], "medium"
        ):
            assessment, llm_review = await review_with_llm(
                text=excerpt,
                keyword_hits=hits,
                jev_results=jev_results,
                acoustic_features=acoustic,
                base_assessment=assessment,
            )

        if jev_results or acoustic.get("anomalies"):
            events.append(
                {
                    "type": "jev_decision",
                    "trigger": trigger,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "jev_results": jev_results,
                    "jev_degraded": self.jev_degraded,
                    "acoustic_features": acoustic,
                    "risk_level": assessment["risk_level"],
                    "risk_score": assessment["risk_score"],
                }
            )

        if self._should_emit_alert(assessment["risk_level"], assessment["categories"]):
            alert_dict = self._monitor.record_alert(
                source="realtime",
                session_id=self.session_id,
                tenant=self.tenant,
                assessment=assessment,
                transcript_excerpt=excerpt,
                keyword_hits=hits,
                jev_results=jev_results,
                acoustic_features=acoustic,
                llm_review=llm_review,
                start_sec=start_sec,
                end_sec=end_sec,
                evidence_pcm=pcm_bytes,
                evidence_sample_rate=self.sample_rate,
                webhook_url=self.webhook_url,
                metadata={"trigger": trigger},
            )
            events.append(
                {
                    "type": "risk_alert",
                    "alert": alert_dict,
                }
            )

        return events
