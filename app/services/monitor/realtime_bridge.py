"""Non-blocking realtime monitoring bridge with O(1) sliding-tail keyword scan."""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import time
from typing import Any, Optional

from app.core.config import settings
from app.core.metrics import get_metrics
from app.services.jev import DEFAULT_REALTIME_PRESETS, get_jev_service

from .acoustic import extract_acoustic_features
from .fusion import RISK_ORDER, evaluate_risk, review_with_llm, risk_level_meets_threshold
from .smoothing import RealtimeAcousticSmoother

logger = logging.getLogger(__name__)


async def _run_realtime_jev(
    *,
    pcm_bytes: bytes,
    sample_rate: int,
    presets: list[str],
    acoustic: dict[str, Any],
    has_hits: bool,
    strict_jev: bool,
    session_id: str,
) -> tuple[dict[str, Any], bool]:
    """Run Jev on non-silent audio windows; skip pure silence to multiply concurrency."""
    is_silent_idle = (
        (not has_hits)
        and float(acoustic.get("silence_ratio", 0.0)) >= 0.88
        and float(acoustic.get("peak_db", 0.0)) < -35.0
    )
    if is_silent_idle or len(pcm_bytes) < sample_rate:
        return {}, False
    jev_service = get_jev_service()
    if not jev_service.is_configured:
        if strict_jev:
            raise RuntimeError("Jev service is not configured but strict_jev=true")
        return {}, True
    try:
        resp = await jev_service.decide_pcm(
            pcm_bytes=pcm_bytes, sample_rate=sample_rate, presets=presets
        )
        return (resp.get("results") or {}), False
    except Exception as exc:
        if strict_jev:
            raise
        logger.warning("Realtime Jev degraded for session %s: %s", session_id, exc)
        return {}, True


class _RollingTranscriptBuffer:
    """Bounded 90s speaker-attributed transcript ring buffer for realtime context & LLM patrol."""

    def __init__(self, max_age_sec: float = 90.0, maxlen: int = 240) -> None:
        self._max_age_sec = max_age_sec
        # Mutable entry: [ts_sec, utt_idx, speaker, text]
        self._items: deque[list[Any]] = deque(maxlen=maxlen)

    def append(
        self,
        ts_sec: float,
        text: str,
        *,
        utt_idx: Optional[int] = None,
        speaker: Optional[str] = None,
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self._items.append([ts_sec, utt_idx, speaker, cleaned])
        cutoff = ts_sec - self._max_age_sec
        while self._items and self._items[0][0] < cutoff:
            self._items.popleft()

    def attach_speaker(self, utt_idx: int, speaker: str) -> None:
        if not speaker:
            return
        for item in self._items:
            if item[1] == utt_idx:
                item[2] = speaker

    def update_text(self, utt_idx: int, new_text: str) -> None:
        cleaned = (new_text or "").strip()
        if not cleaned:
            return
        for item in self._items:
            if item[1] == utt_idx:
                item[3] = cleaned

    def query(
        self, start_sec: float, end_sec: float, current_utterance: str, *, long_context: bool = False
    ) -> str:
        lo = max(0.0, (end_sec - self._max_age_sec) if long_context else (start_sec - 2.0))
        lines: list[str] = []
        last_raw = ""
        for ts, _, spk, txt in self._items:
            if lo <= ts <= end_sec + 1.0:
                if txt == last_raw:
                    continue
                last_raw = txt
                lines.append(f"[{spk}]: {txt}" if (long_context and spk) else txt)
        cur = current_utterance.strip()
        if cur and cur != last_raw:
            lines.append(cur)
        joined = ("\n" if long_context else " ").join(lines)
        return joined[-2000:] if long_context else joined[-600:]


class RealtimeMonitorBridge:
    """Per-WebSocket monitor state: O(1) incremental keyword scan + smoothed dual-channel Jev."""

    def __init__(
        self,
        *,
        monitor_service: Any,
        session_id: str,
        tenant: str = "default",
        scene: str = "general",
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
        self.scene = scene or "general"
        self.enable_keywords = enable_keywords
        self.enable_pinyin = enable_pinyin
        self.enable_jev = enable_jev
        self.strict_jev = strict_jev
        self.enable_llm_review = enable_llm_review
        self.jev_presets = list(jev_presets or DEFAULT_REALTIME_PRESETS)
        self.jev_interval_sec = max(1.0, float(jev_interval_sec))
        self.alert_threshold = alert_threshold
        self.webhook_url = webhook_url
        self.keyword_categories = set(keyword_categories) if keyword_categories else None
        self.cooldown_sec = (
            float(cooldown_sec)
            if cooldown_sec is not None
            else float(settings.MONITOR_ALERT_COOLDOWN_SECONDS)
        )
        self.sample_rate = sample_rate
        self._max_buffer_bytes = int(sample_rate * 2 * max_buffer_sec)

        self._pcm_buffer = bytearray()
        self._bytes_since_periodic = 0
        self._bytes_since_any_eval = 0
        self._total_audio_bytes = 0
        self._utterance_text = ""
        self._transcript_history = _RollingTranscriptBuffer()
        self._smoother = RealtimeAcousticSmoother()
        self._chars_since_llm_review: int = 0
        self._last_llm_review_ts: float = 0.0
        self._seen_hit_keys: set[tuple[str, str, int]] = set()
        self._utterance_hits: list[dict[str, Any]] = []
        self._last_alert_ts_by_key: dict[str, float] = {}
        self._last_any_alert_ts: Optional[float] = None
        self._last_any_alert_rank: int = 0
        self.jev_degraded = False

    @property
    def total_audio_sec(self) -> float:
        return float(self._total_audio_bytes) / float(self.sample_rate * 2)

    def attach_speaker(self, utterance_idx: int, speaker: Optional[str]) -> None:
        """Backfill Nemotron speaker label onto closed utterances in the 90s context buffer."""
        if speaker:
            self._transcript_history.attach_speaker(utterance_idx, speaker)

    def update_utterance_text(self, utterance_idx: int, corrected_text: str) -> None:
        """Backfill LLM-corrected text onto an utterance in the 90s rolling context."""
        self._transcript_history.update_text(utterance_idx, corrected_text)

    def has_unevaluated_tail(self) -> bool:
        """True if un-evaluated audio (>= 0.5s) or pending utterance text/hits remain at session end."""
        return (
            self._bytes_since_any_eval >= self.sample_rate
            or bool(self._utterance_text.strip())
            or bool(self._utterance_hits)
        )

    def feed_audio(self, pcm_bytes: bytes) -> bool:
        """Append PCM16 bytes to rolling ring buffer. Returns True when periodic window is ready."""
        if not pcm_bytes:
            return False
        self._pcm_buffer.extend(pcm_bytes)
        self._total_audio_bytes += len(pcm_bytes)
        self._bytes_since_periodic += len(pcm_bytes)
        self._bytes_since_any_eval += len(pcm_bytes)
        if len(self._pcm_buffer) > self._max_buffer_bytes:
            del self._pcm_buffer[: len(self._pcm_buffer) - self._max_buffer_bytes]
        interval_bytes = int(self.sample_rate * 2 * self.jev_interval_sec)
        if self._bytes_since_periodic >= interval_bytes:
            self._bytes_since_periodic = 0
            return True
        return False

    def snapshot_audio_window(self, max_sec: float = 8.0, *, mark_evaluated: bool = True) -> tuple[bytes, float, float]:
        """Return (pcm_bytes, start_sec, end_sec) for the most recent audio window."""
        end_sec = self.total_audio_sec
        max_bytes = int(self.sample_rate * 2 * max_sec)
        data = bytes(self._pcm_buffer[-max_bytes:]) if self._pcm_buffer else b""
        dur = float(len(data)) / float(self.sample_rate * 2)
        if mark_evaluated:
            self._bytes_since_any_eval = 0
        return data, round(max(0.0, end_sec - dur), 3), round(end_sec, 3)

    def _scan_tail(self, scan_start: int) -> list[dict[str, Any]]:
        """O(1) tail scan over only newly appended chars + keyword-length lookback overlap."""
        tail_slice = self._utterance_text[scan_start:]
        if not tail_slice:
            return []
        hits = self._monitor.scan_text(
            tail_slice, categories=self.keyword_categories, enable_pinyin=self.enable_pinyin
        )
        new_hits: list[dict[str, Any]] = []
        full_len = len(self._utterance_text)
        for hit in hits:
            g_start = scan_start + int(hit["start_pos"])
            g_end = scan_start + int(hit["end_pos"])
            key = (hit["word"], hit["category"], g_start)
            if key in self._seen_hit_keys:
                continue
            self._seen_hit_keys.add(key)
            enriched = dict(hit)
            enriched["start_pos"] = g_start
            enriched["end_pos"] = g_end
            enriched["excerpt"] = self._utterance_text[max(0, g_start - 20) : min(full_len, g_end + 20)]
            enriched["timestamp_sec"] = round(self.total_audio_sec, 3)
            new_hits.append(enriched)
        if new_hits:
            self._utterance_hits.extend(new_hits)
            get_metrics().inc_monitor_keyword_hits(len(new_hits))
        return new_hits

    def recent_transcript(
        self, start_sec: float, end_sec: float, *, long_context: bool = False
    ) -> str:
        """Return rolling transcript (short window or 90s speaker-labeled context)."""
        return self._transcript_history.query(
            start_sec, end_sec, self._utterance_text, long_context=long_context
        )

    def scan_delta(self, delta_text: str) -> list[dict[str, Any]]:
        """Incrementally scan streaming ASR delta text in strict O(1) time per chunk."""
        if not delta_text:
            return []
        prev_len = len(self._utterance_text)
        self._utterance_text += delta_text
        if not self.enable_keywords:
            return []
        detector = getattr(self._monitor, "detector", None)
        max_kw = int(getattr(detector, "max_keyword_length", 12)) if detector is not None else 12
        overlap = max(16, max_kw * 2 + 2)
        scan_start = max(0, prev_len - overlap)
        return self._scan_tail(scan_start)

    def finalize_utterance(
        self, final_text: str = "", *, utterance_idx: Optional[int] = None
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
        """Finalize utterance, returning (new_hits, excerpt, all_utterance_hits) and resetting buffer."""
        new_hits: list[dict[str, Any]] = []
        if final_text and final_text != self._utterance_text:
            self._utterance_text = final_text
            if self.enable_keywords:
                new_hits = self._scan_tail(0)
        excerpt = self._utterance_text
        self._transcript_history.append(
            self.total_audio_sec, excerpt, utt_idx=utterance_idx
        )
        self._chars_since_llm_review += len(excerpt.strip())
        all_hits = list(self._utterance_hits)
        self._utterance_text = ""
        self._seen_hit_keys.clear()
        self._utterance_hits.clear()
        return new_hits, excerpt, all_hits

    def _should_emit_alert(
        self, risk_level: str, categories: list[str], *, has_new_keywords: bool = False
    ) -> bool:
        if not risk_level_meets_threshold(risk_level, self.alert_threshold):
            return False
        now = time.monotonic()
        rank = RISK_ORDER.get(risk_level, 0)
        effective_cooldown = min(self.cooldown_sec, 3.0) if risk_level == "critical" else self.cooldown_sec
        if (
            self._last_any_alert_ts is not None
            and (now - self._last_any_alert_ts) < effective_cooldown
            and rank <= self._last_any_alert_rank
            and not has_new_keywords
        ):
            return False
        dedup_key = f"{risk_level}:{','.join(sorted(categories[:3]))}"
        last_ts = self._last_alert_ts_by_key.get(dedup_key)
        if last_ts is not None and (now - last_ts) < effective_cooldown:
            return False
        self._last_alert_ts_by_key[dedup_key] = now
        self._last_any_alert_ts = now
        self._last_any_alert_rank = rank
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
        """Evaluate acoustic features + dual-channel Jev + fusion and emit non-blocking events."""
        if pcm_bytes is None:
            pcm_bytes, start_sec, end_sec = self.snapshot_audio_window()
        else:
            if end_sec is None:
                end_sec = round(self.total_audio_sec, 3)
            if start_sec is None:
                dur = float(len(pcm_bytes)) / float(self.sample_rate * 2)
                start_sec = round(max(0.0, end_sec - dur), 3)

        hits = list(extra_hits) if extra_hits is not None else list(self._utterance_hits)
        excerpt = (transcript_excerpt or "").strip() or self.recent_transcript(start_sec, end_sec)
        acoustic = await asyncio.to_thread(
            extract_acoustic_features, pcm_bytes, self.sample_rate, text=excerpt
        )

        jev_results: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        if self.enable_jev:
            raw_jev, degraded = await _run_realtime_jev(
                pcm_bytes=pcm_bytes, sample_rate=self.sample_rate, presets=self.jev_presets,
                acoustic=acoustic, has_hits=bool(hits), strict_jev=self.strict_jev, session_id=self.session_id,
            )
            if degraded:
                self.jev_degraded = True
            if raw_jev:
                jev_results = self._smoother.apply(
                    raw_jev, acoustic=acoustic, has_keywords=bool(hits)
                )

        assessment = evaluate_risk(
            keyword_hits=hits, jev_results=jev_results, acoustic_features=acoustic,
            text=excerpt, scene=self.scene,
        )
        llm_review: Optional[dict[str, Any]] = None
        if self.enable_llm_review:
            now_mono = time.monotonic()
            standard_review = risk_level_meets_threshold(assessment["risk_level"], "medium")
            patrol_min_chars = 18 if trigger == "session_end" else 25
            implicit_patrol = (
                trigger in {"utterance_end", "session_end"}
                and self._chars_since_llm_review >= patrol_min_chars
                and (
                    trigger == "session_end"
                    or self._last_llm_review_ts == 0.0
                    or (now_mono - self._last_llm_review_ts) >= 8.0
                )
            )
            if standard_review or implicit_patrol:
                self._chars_since_llm_review = 0
                self._last_llm_review_ts = now_mono
                long_ctx = self.recent_transcript(start_sec, end_sec, long_context=True) or excerpt
                assessment, llm_review = await review_with_llm(
                    text=long_ctx, keyword_hits=hits, jev_results=jev_results,
                    acoustic_features=acoustic, base_assessment=assessment, scene=self.scene,
                )

        if jev_results or acoustic.get("anomalies"):
            events.append(
                {
                    "type": "jev_decision", "trigger": trigger, "start_sec": start_sec, "end_sec": end_sec,
                    "jev_results": jev_results, "jev_degraded": self.jev_degraded,
                    "acoustic_features": acoustic, "risk_level": assessment["risk_level"],
                    "risk_score": assessment["risk_score"],
                }
            )

        if self._should_emit_alert(assessment["risk_level"], assessment["categories"], has_new_keywords=bool(hits)):
            alert_dict = await self._monitor.record_alert_async(
                source="realtime", session_id=self.session_id, tenant=self.tenant,
                assessment=assessment, transcript_excerpt=excerpt, keyword_hits=hits,
                jev_results=jev_results, acoustic_features=acoustic, llm_review=llm_review,
                start_sec=start_sec, end_sec=end_sec, evidence_pcm=pcm_bytes,
                evidence_sample_rate=self.sample_rate, webhook_url=self.webhook_url,
                metadata={"trigger": trigger, "scene": self.scene},
            )
            events.append({"type": "risk_alert", "alert": alert_dict})

        return events
