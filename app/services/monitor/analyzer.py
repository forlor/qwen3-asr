"""Offline/standalone full closed-loop audio monitoring analyzer."""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any, Optional

import numpy as np

from app.core.exceptions import InvalidParameterException
from app.core.metrics import get_metrics
from app.services.jev import DEFAULT_MONITOR_PRESETS, get_jev_service
from app.utils.audio import cleanup_temp_file, generate_temp_audio_path

from .acoustic import extract_acoustic_features
from .alerts import AlertManager
from .fusion import RISK_ORDER, evaluate_risk, review_with_llm, risk_level_meets_threshold
from .keywords import KeywordDetector
from .windows import (
    aggregate_jev_windows,
    float_audio_to_pcm16,
    load_audio_mono_16k,
    select_prioritized_windows,
)

logger = logging.getLogger(__name__)
_EVIDENCE_MAX_SEC = 20.0


class OfflineMonitorAnalyzer:
    """Runs ASR (with normalized WAV retention), keyword scan, acoustics, batched Jev, fusion & alerts."""

    def __init__(self, detector: KeywordDetector, alerts: AlertManager) -> None:
        self._detector = detector
        self._alerts = alerts

    async def _run_asr_and_retain_wav(
        self, audio_path: str, *, language: str, enable_diarization: bool, scene: str = "general"
    ) -> tuple[dict[str, Any], Optional[str]]:
        from app.api.v1.common import build_asr_context
        from app.api.v1.openai_compatible import ResponseFormat, build_transcription_payload
        from app.services.asr.offline_transcription_service import (
            OfflineTranscriptionOptions,
            get_offline_transcription_service,
        )

        retained_wav = generate_temp_audio_path(prefix="mon_norm", suffix=".wav")
        lang_hint, _ = build_asr_context(language, None, None, scene=scene)
        inference_task = await get_offline_transcription_service().start_transcription(
            audio_data=None,
            uploaded_path=audio_path,
            filename=os.path.basename(audio_path),
            options=OfflineTranscriptionOptions(
                sample_rate=16000,
                hotwords=lang_hint,
                enable_speaker_diarization=enable_diarization,
                word_timestamps=False,
                task_id=f"mon-{uuid.uuid4().hex[:12]}",
                retain_normalized_path=retained_wav,
            ),
        )
        asr_result = await inference_task
        payload, _, _ = build_transcription_payload(
            response_format=ResponseFormat.VERBOSE_JSON,
            asr_result=asr_result,
            audio_duration=asr_result.duration,
            language=None if language == "auto" else language,
        )
        return payload, (retained_wav if os.path.isfile(retained_wav) else None)

    def _scan_keywords(
        self,
        transcript: str,
        segments: list[dict[str, Any]],
        *,
        categories: Optional[set[str]],
        enable_pinyin: bool,
    ) -> tuple[list[dict[str, Any]], list[float]]:
        hits, timestamps = [], []
        if segments:
            for seg in segments:
                seg_text = str(seg.get("text") or "")
                if not seg_text:
                    continue
                seg_start, seg_end = seg.get("start"), seg.get("end")
                for h in self._detector.scan(seg_text, categories=categories, enable_pinyin=enable_pinyin):
                    h["start_sec"] = round(float(seg_start), 3) if seg_start is not None else None
                    h["end_sec"] = round(float(seg_end), 3) if seg_end is not None else None
                    if seg.get("speaker"):
                        h["speaker"] = seg["speaker"]
                    if seg_start is not None:
                        timestamps.append(float(seg_start))
                    hits.append(h)
        elif transcript:
            hits = self._detector.scan(transcript, categories=categories, enable_pinyin=enable_pinyin)
        if hits:
            get_metrics().inc_monitor_keyword_hits(len(hits))
        return hits, timestamps

    async def _run_windowed_jev(
        self,
        *,
        effective_audio_path: Optional[str],
        samples: np.ndarray,
        sr: int,
        keyword_timestamps: list[float],
        presets: list[str],
        strict_jev: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
        jev_service = get_jev_service()
        if not jev_service.is_configured:
            if strict_jev:
                raise InvalidParameterException("Jev service is not configured (set ENABLE_JEV=true or JEV_URL)")
            return {}, [], True

        windows = select_prioritized_windows(samples, sr, keyword_timestamps=keyword_timestamps)
        if not windows:
            return {}, [], False

        window_specs = [{"start_sec": s, "end_sec": e, "reason": r} for s, e, r in windows]
        if effective_audio_path and os.path.isfile(effective_audio_path):
            try:
                batch_resp = await jev_service.decide_windows(
                    audio_path=effective_audio_path, windows=window_specs, presets=presets
                )
                jev_windows = list(batch_resp.get("windows") or [])
                if jev_windows:
                    return aggregate_jev_windows(jev_windows), jev_windows, False
            except Exception as exc:
                logger.debug("Batched decide_windows fallback to decide_pcm: %s", exc)

        jev_windows = []
        for w_start, w_end, reason in windows:
            win_pcm = float_audio_to_pcm16(samples[int(w_start * sr) : int(w_end * sr)])
            if not win_pcm:
                continue
            try:
                resp = await jev_service.decide_pcm(pcm_bytes=win_pcm, sample_rate=sr, presets=presets)
                jev_windows.append(
                    {"start_sec": w_start, "end_sec": w_end, "reason": reason, "results": resp.get("results") or {}}
                )
            except Exception as exc:
                if strict_jev:
                    raise
                logger.warning("Jev window [%.1f, %.1f] degraded: %s", w_start, w_end, exc)
                return aggregate_jev_windows(jev_windows), jev_windows, True
        return aggregate_jev_windows(jev_windows), jev_windows, False

    async def _persist_alert(
        self,
        assessment: dict[str, Any],
        samples: np.ndarray,
        sr: int,
        duration_sec: float,
        ctx: dict[str, Any],
    ) -> dict[str, Any]:
        ev_start, ev_end = 0.0, min(duration_sec, _EVIDENCE_MAX_SEC)
        if ctx["keyword_timestamps"]:
            ev_start = max(0.0, ctx["keyword_timestamps"][0] - 5.0)
            ev_end = min(duration_sec, ev_start + _EVIDENCE_MAX_SEC)
        elif ctx["jev_windows"]:
            ev_start = float(ctx["jev_windows"][0]["start_sec"])
            ev_end = min(duration_sec, ev_start + _EVIDENCE_MAX_SEC)
        ev_pcm = (
            float_audio_to_pcm16(samples[int(ev_start * sr) : int(ev_end * sr)])
            if samples.size > 0
            else None
        )
        return await self._alerts.record_alert_async(
            source=ctx["source"],
            session_id=ctx["session_id"],
            job_id=ctx["job_id"],
            tenant=ctx["tenant"],
            assessment=assessment,
            transcript_excerpt=ctx["transcript"][:500],
            keyword_hits=ctx["keyword_hits"],
            jev_results=ctx["jev_results"],
            acoustic_features=ctx["acoustic_features"],
            llm_review=ctx["llm_review"],
            start_sec=round(ev_start, 3),
            end_sec=round(ev_end, 3),
            evidence_pcm=ev_pcm,
            evidence_sample_rate=sr,
            webhook_url=ctx["webhook_url"],
            metadata=ctx["metadata"],
        )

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
        enable_text_correction: bool = False,
        enable_llm_review: bool = False,
        alert_threshold: str = "medium",
        webhook_url: Optional[str] = None,
        source: str = "offline",
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
        tenant: str = "default",
        scene: str = "general",
        keyword_categories: Optional[list[str]] = None,
        save_alert: bool = True,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if alert_threshold not in RISK_ORDER:
            raise InvalidParameterException(f"Invalid alert_threshold: {alert_threshold!r}")
        get_metrics().inc_monitor_analyze()

        retained_wav: Optional[str] = None
        try:
            if asr_payload is None:
                if not audio_path or not os.path.isfile(audio_path):
                    raise InvalidParameterException("audio_path must exist when asr_payload is not provided")
                asr_payload, retained_wav = await self._run_asr_and_retain_wav(
                    audio_path, language=language, enable_diarization=enable_diarization, scene=scene
                )

            effective_audio = retained_wav or (audio_path if audio_path and os.path.isfile(audio_path) else None)
            transcript = str(asr_payload.get("text") or "")
            segments = list(asr_payload.get("segments") or [])
            text_correction_count = 0
            if enable_text_correction and (segments or transcript.strip()):
                from app.services.asr.text_corrector import correct_transcript_segments

                segments, transcript, text_correction_count, _ = await correct_transcript_segments(
                    segments, full_text=transcript, scene=scene
                )
            if effective_audio:
                samples, sr = await asyncio.to_thread(load_audio_mono_16k, effective_audio)
                duration_sec = float(samples.size) / float(sr) if sr > 0 else 0.0
            else:
                samples, sr, duration_sec = np.zeros(0, dtype=np.float32), 16000, float(asr_payload.get("duration") or 0.0)

            cat_set = set(keyword_categories) if keyword_categories else None
            keyword_hits, keyword_timestamps = (
                self._scan_keywords(transcript, segments, categories=cat_set, enable_pinyin=enable_pinyin)
                if enable_keywords
                else ([], [])
            )
            acoustic_features = (
                await asyncio.to_thread(extract_acoustic_features, samples, sr, text=transcript, segments=segments)
                if samples.size > 0
                else {"duration_sec": round(duration_sec, 3), "anomalies": []}
            )
            jev_results, jev_windows, jev_degraded = (
                await self._run_windowed_jev(
                    effective_audio_path=effective_audio,
                    samples=samples,
                    sr=sr,
                    keyword_timestamps=keyword_timestamps,
                    presets=list(jev_presets or DEFAULT_MONITOR_PRESETS),
                    strict_jev=strict_jev,
                )
                if enable_jev and samples.size > 0
                else ({}, [], False)
            )

            assessment = evaluate_risk(
                keyword_hits=keyword_hits,
                jev_results=jev_results,
                acoustic_features=acoustic_features,
                text=transcript,
                scene=scene,
            )
            llm_review: Optional[dict[str, Any]] = None
            if enable_llm_review:
                dialogue_lines = [
                    f"[{s['speaker']}]: {s['text']}" if s.get("speaker") else str(s.get("text") or "")
                    for s in segments
                    if str(s.get("text") or "").strip()
                ]
                llm_text = "\n".join(dialogue_lines) if dialogue_lines else transcript
                assessment, llm_review = await review_with_llm(
                    text=llm_text,
                    keyword_hits=keyword_hits,
                    jev_results=jev_results,
                    acoustic_features=acoustic_features,
                    base_assessment=assessment,
                    scene=scene,
                )

            alert_dict = None
            if save_alert and risk_level_meets_threshold(assessment["risk_level"], alert_threshold):
                alert_dict = await self._persist_alert(
                    assessment, samples, sr, duration_sec,
                    {
                        "source": source, "session_id": session_id, "job_id": job_id, "tenant": tenant,
                        "transcript": transcript, "keyword_hits": keyword_hits, "keyword_timestamps": keyword_timestamps,
                        "jev_results": jev_results, "jev_windows": jev_windows, "acoustic_features": acoustic_features,
                        "llm_review": llm_review, "webhook_url": webhook_url, "metadata": metadata,
                    },
                )

            return {
                "risk_level": assessment["risk_level"], "risk_score": assessment["risk_score"],
                "categories": assessment["categories"], "summary": assessment["summary"],
                "reasons": assessment["reasons"], "recommended_action": assessment["recommended_action"],
                "duration_sec": round(duration_sec, 3), "transcript": transcript, "segments": segments,
                "text_correction_count": text_correction_count,
                "keyword_hits": keyword_hits, "acoustic_features": acoustic_features,
                "jev_results": jev_results, "jev_windows": jev_windows, "jev_degraded": jev_degraded,
                "llm_review": llm_review, "alert": alert_dict,
            }
        finally:
            if retained_wav:
                cleanup_temp_file(retained_wav)
