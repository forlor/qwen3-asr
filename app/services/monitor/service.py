"""High-level Intelligent Audio Monitoring & Risk Assessment Service."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.core.config import settings
from app.core.exceptions import InvalidParameterException
from app.core.metrics import get_metrics
from app.services.jev import DEFAULT_MONITOR_PRESETS, get_jev_service

from .acoustic import extract_acoustic_features
from .fusion import (
    RISK_ORDER,
    evaluate_risk,
    review_with_llm,
    risk_level_meets_threshold,
)
from .keywords import KeywordDetector
from .realtime_bridge import RealtimeMonitorBridge
from .store import AlertRecord, KeywordRecord, SQLiteMonitorStore
from .webhook import AlertWebhookDispatcher

logger = logging.getLogger(__name__)

_MAX_JEV_WINDOWS = 12
_WINDOW_SEC = 15.0
_EVIDENCE_MAX_SEC = 20.0


def _write_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _float_audio_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _aggregate_jev_windows(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-window Jev results by taking the highest-risk signal across windows."""
    aggregated: dict[str, Any] = {}
    emotion_priority = {"angry": 4, "fearful": 4, "sad": 3, "anxious": 2, "calm": 1}

    for win in windows:
        results = win.get("results") or {}
        for key, entry in results.items():
            if not isinstance(entry, dict):
                continue
            task = entry.get("task")
            if key not in aggregated:
                aggregated[key] = dict(entry)
                continue
            cur = aggregated[key]
            if task == "noul":
                if float(entry.get("yes_prob") or 0.0) > float(cur.get("yes_prob") or 0.0):
                    aggregated[key] = dict(entry)
            elif task == "score":
                if key == "audio_quality":
                    # Worst quality (lowest score)
                    if float(entry.get("score") or 5.0) < float(cur.get("score") or 5.0):
                        aggregated[key] = dict(entry)
                else:
                    # Highest risk severity
                    if float(entry.get("score") or 0.0) > float(cur.get("score") or 0.0):
                        aggregated[key] = dict(entry)
            elif task == "choice":
                cur_p = emotion_priority.get(str(cur.get("label") or "").lower(), 0)
                new_p = emotion_priority.get(str(entry.get("label") or "").lower(), 0)
                if new_p > cur_p or (
                    new_p == cur_p
                    and float(entry.get("confidence") or 0.0)
                    > float(cur.get("confidence") or 0.0)
                ):
                    aggregated[key] = dict(entry)
    return aggregated


def _select_prioritized_windows(
    samples: np.ndarray,
    sample_rate: int,
    *,
    keyword_timestamps: list[float],
    window_sec: float = _WINDOW_SEC,
    max_windows: int = _MAX_JEV_WINDOWS,
) -> list[tuple[float, float, str]]:
    """Select up to max_windows (start_sec, end_sec, reason) prioritizing keyword hits & loud spikes."""
    duration = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
    if duration <= 0:
        return []
    if duration <= window_sec + 5.0:
        return [(0.0, round(duration, 3), "full_audio")]

    # Build candidate non-overlapping windows
    candidates: list[tuple[float, float, float, bool]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + window_sec)
        if end - t < 1.0 and candidates:
            break
        s_idx = int(t * sample_rate)
        e_idx = int(end * sample_rate)
        seg = samples[s_idx:e_idx]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        has_kw = any(t - 1.0 <= ts <= end + 1.0 for ts in keyword_timestamps)
        candidates.append((round(t, 3), round(end, 3), rms, has_kw))
        t += window_sec

    if len(candidates) <= max_windows:
        return [
            (s, e, "keyword_hit" if kw else "coverage")
            for s, e, _, kw in candidates
        ]

    selected: dict[int, str] = {}
    # 1) All keyword-hit windows first
    for idx, (_, _, _, has_kw) in enumerate(candidates):
        if has_kw and len(selected) < max_windows:
            selected[idx] = "keyword_hit"

    # 2) Highest energy / loudness spike windows
    by_rms = sorted(
        range(len(candidates)), key=lambda i: candidates[i][2], reverse=True
    )
    for idx in by_rms:
        if len(selected) >= max_windows:
            break
        if idx not in selected and len(selected) < max_windows - 2:
            selected[idx] = "loudness_peak"

    # 3) Even coverage for remaining slots
    remaining_slots = max_windows - len(selected)
    if remaining_slots > 0:
        step = max(1, len(candidates) // remaining_slots)
        for idx in range(0, len(candidates), step):
            if len(selected) >= max_windows:
                break
            if idx not in selected:
                selected[idx] = "coverage"

    return [
        (candidates[i][0], candidates[i][1], selected[i])
        for i in sorted(selected.keys())
    ]


class MonitorService:
    """Unified monitoring service: keywords, acoustic features, Jev, fusion, alerts & webhooks."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        storage_dir: Optional[str] = None,
        seed_defaults: Optional[bool] = None,
        webhook_dispatcher: Optional[AlertWebhookDispatcher] = None,
    ) -> None:
        self._db_path = db_path or settings.MONITOR_DB_PATH
        self._storage_dir = Path(storage_dir or settings.MONITOR_STORAGE_DIR)
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._store = SQLiteMonitorStore(self._db_path)
        use_seed = (
            settings.MONITOR_SEED_DEFAULT_KEYWORDS
            if seed_defaults is None
            else bool(seed_defaults)
        )
        self._detector = KeywordDetector(self._store, seed_defaults=use_seed)
        self._dispatcher = (
            webhook_dispatcher
            if webhook_dispatcher is not None
            else AlertWebhookDispatcher(self._store)
        )
        self._cleanup_task: Optional[asyncio.Task[None]] = None
        self._started = False

    @property
    def store(self) -> SQLiteMonitorStore:
        return self._store

    @property
    def detector(self) -> KeywordDetector:
        return self._detector

    @property
    def dispatcher(self) -> AlertWebhookDispatcher:
        return self._dispatcher

    async def start(self) -> None:
        if self._started:
            return
        await self._dispatcher.start()
        self._started = True
        self._cleanup_task = asyncio.create_task(
            self._cleanup_loop(), name="monitor-alert-cleanup"
        )
        logger.info(
            "MonitorService started: keywords=%d, db=%s",
            self._detector.keyword_count,
            self._db_path,
        )

    async def stop(self) -> None:
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
        await self._dispatcher.stop()
        self._started = False

    def close(self) -> None:
        self._store.close()

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(300)
                self.cleanup_expired_alerts()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Monitor alert cleanup loop error: %s", exc)

    def cleanup_expired_alerts(self) -> int:
        count, evidence_paths = self._store.cleanup_alerts(
            retention_hours=settings.MONITOR_ALERT_RETENTION_HOURS,
            max_alerts=settings.MONITOR_MAX_ALERTS,
        )
        for path in evidence_paths:
            try:
                if path and os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        return count

    # ---- Keyword Management ----

    def list_keywords(
        self,
        *,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        enabled_only: bool = False,
        tenant: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        records = self._store.list_keywords(
            category=category,
            severity=severity,
            enabled_only=enabled_only,
            tenant=tenant,
            limit=limit,
            offset=offset,
        )
        return [r.to_public_dict() for r in records]

    def upsert_keywords(
        self, items: list[dict[str, Any]], *, tenant: str = "default"
    ) -> list[dict[str, Any]]:
        valid_severities = {"low", "medium", "high", "critical"}
        valid_modes = {"exact", "pinyin", "both"}
        normalized: list[dict[str, Any]] = []
        for item in items:
            word = str(item.get("word") or "").strip()
            if not word:
                raise InvalidParameterException("Keyword 'word' must not be empty")
            severity = str(item.get("severity") or "high").strip().lower()
            if severity not in valid_severities:
                raise InvalidParameterException(
                    f"Invalid severity {severity!r}; expected one of {sorted(valid_severities)}"
                )
            mode = str(item.get("match_mode") or "both").strip().lower()
            if mode not in valid_modes:
                raise InvalidParameterException(
                    f"Invalid match_mode {mode!r}; expected one of {sorted(valid_modes)}"
                )
            normalized.append(
                {
                    "word": word,
                    "category": str(item.get("category") or "custom").strip() or "custom",
                    "severity": severity,
                    "match_mode": mode,
                    "enabled": bool(item.get("enabled", True)),
                    "tenant": str(item.get("tenant") or tenant),
                    "description": str(item.get("description") or "").strip(),
                }
            )
        records = self._store.bulk_upsert_keywords(normalized, default_tenant=tenant)
        self._detector.reload()
        return [r.to_public_dict() for r in records]

    def delete_keyword(self, keyword_id: str) -> Optional[dict[str, Any]]:
        deleted = self._store.delete_keyword(keyword_id)
        if deleted is None:
            return None
        self._detector.reload()
        return deleted.to_public_dict()

    def scan_text(
        self,
        text: str,
        *,
        categories: Optional[set[str]] = None,
        enable_pinyin: bool = True,
    ) -> list[dict[str, Any]]:
        return self._detector.scan(
            text, categories=categories, enable_pinyin=enable_pinyin
        )

    # ---- Alerts & Evidence ----

    def record_alert(
        self,
        *,
        source: str,
        assessment: dict[str, Any],
        transcript_excerpt: str = "",
        keyword_hits: Optional[list[dict[str, Any]]] = None,
        jev_results: Optional[dict[str, Any]] = None,
        acoustic_features: Optional[dict[str, Any]] = None,
        llm_review: Optional[dict[str, Any]] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        evidence_pcm: Optional[bytes] = None,
        evidence_sample_rate: int = 16000,
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
        tenant: str = "default",
        webhook_url: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        alert_id = f"alert_{uuid.uuid4().hex[:16]}"
        evidence_path: Optional[str] = None
        if evidence_pcm:
            target = self._storage_dir / f"{alert_id}.wav"
            try:
                _write_pcm16_wav(target, evidence_pcm, evidence_sample_rate)
                evidence_path = str(target)
            except Exception as exc:
                logger.warning("Failed to save alert evidence WAV %s: %s", target, exc)

        resolved_webhook = (webhook_url or settings.MONITOR_WEBHOOK_URL or "").strip() or None
        initial_wh_status = "pending" if resolved_webhook else "none"
        record = self._store.create_alert(
            alert_id=alert_id,
            source=source,
            session_id=session_id,
            job_id=job_id,
            tenant=tenant,
            risk_level=str(assessment["risk_level"]),
            risk_score=float(assessment["risk_score"]),
            categories=list(assessment.get("categories") or []),
            summary=str(assessment.get("summary") or ""),
            transcript_excerpt=transcript_excerpt[:1000],
            keyword_hits=keyword_hits or [],
            jev_results=jev_results or {},
            acoustic_features=acoustic_features or {},
            llm_review=llm_review,
            start_sec=start_sec,
            end_sec=end_sec,
            evidence_path=evidence_path,
            webhook_url=resolved_webhook,
            webhook_status=initial_wh_status,
            metadata=metadata,
        )
        get_metrics().inc_monitor_alert()
        public = record.to_public_dict()
        if resolved_webhook:
            self._dispatcher.enqueue(public, resolved_webhook)
        return public

    def list_alerts(
        self,
        *,
        status: Optional[str] = None,
        risk_level: Optional[str] = None,
        source: Optional[str] = None,
        session_id: Optional[str] = None,
        tenant: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self._store.list_alerts(
            status=status,
            risk_level=risk_level,
            source=source,
            session_id=session_id,
            tenant=tenant,
            limit=limit,
            offset=offset,
        )
        return [r.to_public_dict() for r in rows]

    def get_alert(self, alert_id: str) -> Optional[AlertRecord]:
        return self._store.get_alert(alert_id)

    def acknowledge_alert(
        self,
        alert_id: str,
        *,
        status: str = "acknowledged",
        operator: str = "",
        note: str = "",
    ) -> Optional[dict[str, Any]]:
        try:
            updated = self._store.acknowledge_alert(
                alert_id, status=status, operator=operator, note=note
            )
        except ValueError as exc:
            raise InvalidParameterException(str(exc)) from exc
        return updated.to_public_dict() if updated is not None else None

    def status_summary(self) -> dict[str, Any]:
        counts = self._store.count_alerts_by_status()
        return {
            "keywords_count": self._detector.keyword_count,
            "pending_alerts": counts.get("pending", 0),
            "alerts_by_status": counts,
        }

    def create_realtime_bridge(self, **kwargs: Any) -> RealtimeMonitorBridge:
        return RealtimeMonitorBridge(monitor_service=self, **kwargs)

    # ---- Offline / Standalone Full Closed-Loop Analysis ----

    def _load_audio_mono_16k(self, audio_path: str) -> tuple[np.ndarray, int]:
        try:
            from app.utils.audio_processor import AudioProcessor

            audio_np, sr = AudioProcessor.load_audio_from_file(
                audio_path, target_sr=16000
            )
            return np.asarray(audio_np, dtype=np.float32), int(sr)
        except Exception:
            import soundfile as sf

            data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=-1)
            return np.asarray(data, dtype=np.float32), int(sr)

    async def analyze_audio(
        self,
        audio_path: Optional[str],
        *,
        asr_payload: Optional[dict[str, Any]] = None,
        language: str = "auto",
        enable_diarization: bool = True,
        enable_keywords: bool = True,
        enable_pinyin: bool = True,
        enable_jev: bool = True,
        strict_jev: bool = False,
        jev_presets: Optional[list[str]] = None,
        enable_llm_review: bool = False,
        alert_threshold: str = "medium",
        webhook_url: Optional[str] = None,
        source: str = "offline",
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
        tenant: str = "default",
        keyword_categories: Optional[list[str]] = None,
        save_alert: bool = True,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run full ASR + sensitive keywords + objective acoustics + Jev + fusion + optional LLM review + alert."""
        if alert_threshold not in RISK_ORDER:
            raise InvalidParameterException(
                f"Invalid alert_threshold: {alert_threshold!r}"
            )
        get_metrics().inc_monitor_analyze()

        # 1) Reuse existing ASR payload or transcribe audio
        if asr_payload is None:
            if not audio_path or not os.path.isfile(audio_path):
                raise InvalidParameterException(
                    "audio_path must exist when asr_payload is not provided"
                )
            from app.api.v1.openai_compatible import (
                ResponseFormat,
                build_transcription_payload,
            )
            from app.services.asr.offline_transcription_service import (
                OfflineTranscriptionOptions,
                get_offline_transcription_service,
            )

            transcription_service = get_offline_transcription_service()
            lang_hint = (
                f"Languages: {language.strip()}"
                if language and language.strip() and language.strip().lower() != "auto"
                else ""
            )
            inference_task = await transcription_service.start_transcription(
                audio_data=None,
                uploaded_path=audio_path,
                filename=os.path.basename(audio_path),
                options=OfflineTranscriptionOptions(
                    sample_rate=16000,
                    hotwords=lang_hint,
                    enable_speaker_diarization=enable_diarization,
                    word_timestamps=False,
                    task_id=f"mon-{uuid.uuid4().hex[:12]}",
                ),
            )
            asr_result = await inference_task
            asr_payload, _, _ = build_transcription_payload(
                response_format=ResponseFormat.VERBOSE_JSON,
                asr_result=asr_result,
                audio_duration=asr_result.duration,
                language=None if language == "auto" else language,
            )

        transcript = str(asr_payload.get("text") or "")
        segments = list(asr_payload.get("segments") or [])

        # 2) Load mono 16kHz audio if file is present
        if audio_path and os.path.isfile(audio_path):
            samples, sr = await asyncio.to_thread(self._load_audio_mono_16k, audio_path)
            duration_sec = float(samples.size) / float(sr) if sr > 0 else 0.0
        else:
            samples = np.zeros(0, dtype=np.float32)
            sr = 16000
            duration_sec = float(asr_payload.get("duration") or 0.0)

        # 3) Sensitive keyword scan (segment-aware to attach timestamps when available)
        cat_set = set(keyword_categories) if keyword_categories else None
        keyword_hits: list[dict[str, Any]] = []
        keyword_timestamps: list[float] = []
        if enable_keywords:
            if segments:
                for seg in segments:
                    seg_text = str(seg.get("text") or "")
                    if not seg_text:
                        continue
                    seg_hits = self.scan_text(
                        seg_text, categories=cat_set, enable_pinyin=enable_pinyin
                    )
                    seg_start = seg.get("start")
                    seg_end = seg.get("end")
                    for h in seg_hits:
                        h["start_sec"] = (
                            round(float(seg_start), 3)
                            if seg_start is not None
                            else None
                        )
                        h["end_sec"] = (
                            round(float(seg_end), 3) if seg_end is not None else None
                        )
                        if seg.get("speaker"):
                            h["speaker"] = seg["speaker"]
                        if seg_start is not None:
                            keyword_timestamps.append(float(seg_start))
                        keyword_hits.append(h)
            elif transcript:
                keyword_hits = self.scan_text(
                    transcript, categories=cat_set, enable_pinyin=enable_pinyin
                )
            if keyword_hits:
                get_metrics().inc_monitor_keyword_hits(len(keyword_hits))

        # 4) Objective CPU acoustic + dialogue behavioral features
        if samples.size > 0:
            acoustic_features = await asyncio.to_thread(
                extract_acoustic_features,
                samples,
                sr,
                text=transcript,
                segments=segments,
            )
        else:
            acoustic_features = {
                "duration_sec": round(duration_sec, 3),
                "anomalies": [],
            }

        # 5) Windowed Jev paralinguistic & audio-event evaluation
        jev_windows: list[dict[str, Any]] = []
        jev_results: dict[str, Any] = {}
        jev_degraded = False
        target_presets = list(jev_presets or DEFAULT_MONITOR_PRESETS)

        if enable_jev and samples.size > 0:
            jev_service = get_jev_service()
            if not jev_service.is_configured:
                if strict_jev:
                    raise InvalidParameterException(
                        "Jev service is not configured (set ENABLE_JEV=true or JEV_URL)"
                    )
                jev_degraded = True
            else:
                windows = _select_prioritized_windows(
                    samples, sr, keyword_timestamps=keyword_timestamps
                )
                for w_start, w_end, reason in windows:
                    s_idx = int(w_start * sr)
                    e_idx = int(w_end * sr)
                    win_pcm = _float_audio_to_pcm16(samples[s_idx:e_idx])
                    if not win_pcm:
                        continue
                    try:
                        resp = await jev_service.decide_pcm(
                            pcm_bytes=win_pcm,
                            sample_rate=sr,
                            presets=target_presets,
                        )
                        win_res = resp.get("results") or {}
                        jev_windows.append(
                            {
                                "start_sec": w_start,
                                "end_sec": w_end,
                                "reason": reason,
                                "results": win_res,
                            }
                        )
                    except Exception as exc:
                        if strict_jev:
                            raise
                        jev_degraded = True
                        logger.warning(
                            "Jev window [%.1f, %.1f] degraded: %s", w_start, w_end, exc
                        )
                        break
                if jev_windows:
                    jev_results = _aggregate_jev_windows(jev_windows)

        # 6) Multi-signal risk fusion
        assessment = evaluate_risk(
            keyword_hits=keyword_hits,
            jev_results=jev_results,
            acoustic_features=acoustic_features,
            text=transcript,
        )

        # 7) Optional external LLM context review (false-positive suppression + implicit risk)
        llm_review: Optional[dict[str, Any]] = None
        if enable_llm_review:
            assessment, llm_review = await review_with_llm(
                text=transcript,
                keyword_hits=keyword_hits,
                jev_results=jev_results,
                acoustic_features=acoustic_features,
                base_assessment=assessment,
            )

        # 8) Closed-loop alert persistence + evidence clip cropping + async webhook
        alert_dict: Optional[dict[str, Any]] = None
        if save_alert and risk_level_meets_threshold(
            assessment["risk_level"], alert_threshold
        ):
            ev_start = 0.0
            ev_end = min(duration_sec, _EVIDENCE_MAX_SEC)
            if keyword_timestamps:
                center = keyword_timestamps[0]
                ev_start = max(0.0, center - 5.0)
                ev_end = min(duration_sec, ev_start + _EVIDENCE_MAX_SEC)
            elif jev_windows:
                ev_start = float(jev_windows[0]["start_sec"])
                ev_end = min(duration_sec, ev_start + _EVIDENCE_MAX_SEC)

            ev_pcm = (
                _float_audio_to_pcm16(
                    samples[int(ev_start * sr) : int(ev_end * sr)]
                )
                if samples.size > 0
                else None
            )
            alert_dict = self.record_alert(
                source=source,
                session_id=session_id,
                job_id=job_id,
                tenant=tenant,
                assessment=assessment,
                transcript_excerpt=transcript[:500],
                keyword_hits=keyword_hits,
                jev_results=jev_results,
                acoustic_features=acoustic_features,
                llm_review=llm_review,
                start_sec=round(ev_start, 3),
                end_sec=round(ev_end, 3),
                evidence_pcm=ev_pcm,
                evidence_sample_rate=sr,
                webhook_url=webhook_url,
                metadata=metadata,
            )

        return {
            "risk_level": assessment["risk_level"],
            "risk_score": assessment["risk_score"],
            "categories": assessment["categories"],
            "summary": assessment["summary"],
            "reasons": assessment["reasons"],
            "recommended_action": assessment["recommended_action"],
            "duration_sec": round(duration_sec, 3),
            "transcript": transcript,
            "segments": segments,
            "keyword_hits": keyword_hits,
            "acoustic_features": acoustic_features,
            "jev_results": jev_results,
            "jev_windows": jev_windows,
            "jev_degraded": jev_degraded,
            "llm_review": llm_review,
            "alert": alert_dict,
        }


_monitor_service: Optional[MonitorService] = None


def get_monitor_service() -> MonitorService:
    global _monitor_service
    if _monitor_service is None:
        _monitor_service = MonitorService()
    return _monitor_service


def reset_monitor_service_for_tests(service: Optional[MonitorService] = None) -> None:
    global _monitor_service
    if _monitor_service is not None and _monitor_service is not service:
        try:
            _monitor_service.close()
        except Exception:
            pass
    _monitor_service = service
