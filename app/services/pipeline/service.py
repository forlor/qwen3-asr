"""Composable offline pipeline orchestration: ASR + optional Translation + optional TTS."""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from app.core.exceptions import DefaultServerErrorException, InvalidParameterException
from app.services.translation import get_translation_service
from app.services.tts import get_tts_service
from app.services.voices import get_voice_service

logger = logging.getLogger(__name__)


def resolve_direction_langs(direction: str) -> tuple[str, str]:
    clean = (direction or "auto").strip().lower()
    if clean == "zh2en":
        return "zh", "en"
    if clean == "en2zh":
        return "en", "zh"
    if clean == "auto":
        return "auto", "auto"
    raise InvalidParameterException(
        f"Invalid translation_direction: {direction} (expected auto, zh2en, or en2zh)"
    )


async def run_post_asr_pipeline(
    *,
    asr_payload: dict[str, Any],
    asr_elapsed_ms: float = 0.0,
    audio_path: Optional[str] = None,
    enable_translation: bool = False,
    translation_direction: str = "auto",
    translation_glossary: Optional[dict[str, str]] = None,
    translation_context: str = "",
    translate_segments: bool = True,
    enable_text_correction: bool = False,
    text_correction_scene: str = "general",
    text_correction_hotwords: str = "",
    enable_tts: bool = False,
    tts_source: str = "auto",
    tts_voice: Optional[str] = None,
    tts_prompt_wav_path: Optional[str] = None,
    tts_prompt_text: str = "",
    tts_instruct: str = "",
    tts_speed: float = 1.0,
    tts_auto_prosody: bool = False,
    tts_response_format: str = "wav",
    enable_monitor: bool = False,
    monitor_enable_jev: bool = True,
    monitor_strict_jev: bool = False,
    monitor_jev_presets: Optional[list[str]] = None,
    monitor_enable_llm_review: bool = False,
    monitor_scene: str = "general",
    monitor_alert_threshold: str = "medium",
    monitor_webhook_url: Optional[str] = None,
    monitor_keyword_categories: Optional[list[str]] = None,
    monitor_save_alert: bool = True,
    monitor_source: str = "offline",
    monitor_job_id: Optional[str] = None,
    monitor_tenant: str = "default",
    audio_output_path: Optional[str] = None,
    audio_url: Optional[str] = None,
    include_audio_base64: bool = True,
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> tuple[dict[str, Any], Optional[bytes], Optional[str]]:
    """Run optional Translation, TTS, and Intelligent Monitor stages on top of ASR output."""
    clean_tts_source = (tts_source or "auto").strip().lower()
    if clean_tts_source not in {"auto", "translated", "asr"}:
        raise InvalidParameterException(
            f"Invalid tts_source: {tts_source} (expected auto, translated, or asr)"
        )
    if enable_tts and clean_tts_source == "translated" and not enable_translation:
        raise InvalidParameterException(
            "tts_source='translated' requires enable_translation=true"
        )

    clean_fmt = (tts_response_format or "wav").strip().lower()
    if enable_tts and clean_fmt not in {"wav", "mp3", "pcm"}:
        raise InvalidParameterException(
            f"Unsupported tts_response_format: {tts_response_format} (expected wav, mp3, or pcm)"
        )

    src_lang_req, tgt_lang_req = resolve_direction_langs(translation_direction)
    timings_ms: dict[str, float] = {"asr": round(asr_elapsed_ms, 2)}
    total_started = time.perf_counter()

    # Optional Stage 1.5: Dialogue-context semantic ASR correction before MT/TTS/Monitor
    text_correction_block: dict[str, Any] = {"enabled": False}
    if enable_text_correction:
        from app.services.asr.text_corrector import correct_transcript_segments

        tc_start = time.perf_counter()
        raw_full = str(asr_payload.get("text") or "")
        orig_segs = list(asr_payload.get("segments") or [])
        upd_segs, upd_full, changed_cnt, tc_degraded = await correct_transcript_segments(
            orig_segs,
            full_text=raw_full,
            scene=text_correction_scene,
            hotwords=text_correction_hotwords,
        )
        asr_payload["segments"] = upd_segs
        if upd_full and upd_full != raw_full:
            asr_payload["raw_text"] = raw_full
            asr_payload["text"] = upd_full
        timings_ms["text_correction"] = round((time.perf_counter() - tc_start) * 1000.0, 2)
        text_correction_block = {
            "enabled": True,
            "corrected_segments": changed_cnt,
            "degraded": tc_degraded,
        }

    # Stage 2: Optional Translation
    translation_block: dict[str, Any] = {"enabled": False}
    translated_full_text = ""

    if enable_translation:
        if progress_callback is not None:
            progress_callback("translating", 78)
        mt_service = get_translation_service()
        if not mt_service.is_configured:
            raise DefaultServerErrorException(
                "Translation backend not configured (set TRANSLATION_API_BASE)"
            )
        t_start = time.perf_counter()
        raw_segments = asr_payload.get("segments") or []
        asr_full_text = str(asr_payload.get("text") or "").strip()

        if translate_segments and raw_segments:
            non_empty_indices = [
                idx
                for idx, seg in enumerate(raw_segments)
                if str(seg.get("text") or "").strip()
            ]
            texts_to_translate = [
                str(raw_segments[idx]["text"]).strip() for idx in non_empty_indices
            ]
            batch_results = (
                await mt_service.translate_batch(
                    texts_to_translate,
                    source_lang=src_lang_req,
                    target_lang=tgt_lang_req,
                    glossary=translation_glossary or {},
                    context=translation_context,
                )
                if texts_to_translate
                else []
            )
            result_map = {
                idx: res for idx, res in zip(non_empty_indices, batch_results)
            }
            translated_segments: list[dict[str, Any]] = []
            joined_lines: list[str] = []
            detected_src = src_lang_req
            detected_tgt = tgt_lang_req
            model_name = ""
            for idx, seg in enumerate(raw_segments):
                mt_res = result_map.get(idx)
                t_text = mt_res.translated_text if mt_res is not None else ""
                if mt_res is not None:
                    detected_src = mt_res.source_lang
                    detected_tgt = mt_res.target_lang
                    model_name = mt_res.model
                if t_text:
                    joined_lines.append(t_text)
                translated_segments.append(
                    {
                        "id": seg.get("id", idx),
                        "start": seg.get("start", 0.0),
                        "end": seg.get("end", 0.0),
                        "speaker": seg.get("speaker"),
                        "text": seg.get("text", ""),
                        "translated_text": t_text,
                    }
                )
            translated_full_text = "\n".join(joined_lines)
            translation_block = {
                "enabled": True,
                "direction": translation_direction,
                "source_lang": detected_src,
                "target_lang": detected_tgt,
                "model": model_name,
                "translated_text": translated_full_text,
                "segments": translated_segments,
            }
        elif asr_full_text:
            mt_res = await mt_service.translate(
                asr_full_text,
                source_lang=src_lang_req,
                target_lang=tgt_lang_req,
                glossary=translation_glossary or {},
                context=translation_context,
            )
            translated_full_text = mt_res.translated_text
            translation_block = {
                "enabled": True,
                "direction": translation_direction,
                "source_lang": mt_res.source_lang,
                "target_lang": mt_res.target_lang,
                "model": mt_res.model,
                "translated_text": translated_full_text,
                "segments": [],
            }
        else:
            translation_block = {
                "enabled": True,
                "direction": translation_direction,
                "source_lang": src_lang_req,
                "target_lang": tgt_lang_req,
                "model": "",
                "translated_text": "",
                "segments": [],
            }

        timings_ms["translation"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        if progress_callback is not None:
            progress_callback("translating", 85)

    # Stage 3: Optional TTS
    tts_block: dict[str, Any] = {"enabled": False}
    synthesized_bytes: Optional[bytes] = None
    synthesized_media_type: Optional[str] = None

    if enable_tts:
        if progress_callback is not None:
            progress_callback("synthesizing", 90)
        tts_service = get_tts_service()
        if not tts_service.is_configured:
            raise DefaultServerErrorException(
                "TTS service is not enabled or TTS_URL is not configured (set ENABLE_TTS=true)"
            )

        if clean_tts_source == "translated" or (
            clean_tts_source == "auto" and enable_translation
        ):
            chosen_source = "translated"
            text_for_tts = translated_full_text.strip()
        else:
            chosen_source = "asr"
            text_for_tts = str(asr_payload.get("text") or "").strip()

        if tts_prompt_wav_path and os.path.isfile(tts_prompt_wav_path):
            resolved_voice_id = "custom_upload"
            prompt_wav = tts_prompt_wav_path
            prompt_txt = (tts_prompt_text or "").strip()
        else:
            resolved_voice_id, prompt_wav, prompt_txt = get_voice_service().resolve_voice(
                tts_voice
            )
            if tts_prompt_text and tts_prompt_text.strip():
                prompt_txt = tts_prompt_text.strip()

        tts_start = time.perf_counter()
        if text_for_tts:
            synthesized_bytes, synthesized_media_type, sample_rate = (
                await tts_service.synthesize_bytes(
                    text=text_for_tts,
                    prompt_wav_path=prompt_wav,
                    prompt_text=prompt_txt,
                    instruct=tts_instruct,
                    speed=tts_speed,
                    response_format=clean_fmt,
                    auto_prosody=tts_auto_prosody,
                )
            )
            if audio_output_path:
                Path(audio_output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(audio_output_path).write_bytes(synthesized_bytes)
        else:
            synthesized_bytes = b""
            synthesized_media_type = (
                "audio/mpeg"
                if clean_fmt == "mp3"
                else ("audio/pcm" if clean_fmt == "pcm" else "audio/wav")
            )
            sample_rate = 24000

        timings_ms["tts"] = round((time.perf_counter() - tts_start) * 1000.0, 2)
        tts_block = {
            "enabled": True,
            "source": chosen_source,
            "text": text_for_tts,
            "voice": resolved_voice_id,
            "instruct": tts_instruct,
            "speed": tts_speed,
            "format": clean_fmt,
            "sample_rate": sample_rate,
            "audio_bytes": len(synthesized_bytes),
        }
        if audio_url:
            tts_block["audio_url"] = audio_url
        if include_audio_base64 and synthesized_bytes is not None:
            tts_block["audio_base64"] = base64.b64encode(synthesized_bytes).decode(
                "ascii"
            )
        if progress_callback is not None:
            progress_callback("synthesizing", 98)

    # Stage 4: Optional Intelligent Monitoring & Risk Assessment
    monitor_block: dict[str, Any] = {"enabled": False}
    if enable_monitor:
        if progress_callback is not None:
            progress_callback("monitoring", 99)
        from app.services.monitor import get_monitor_service

        mon_start = time.perf_counter()
        mon_res = await get_monitor_service().analyze_audio(
            audio_path,
            asr_payload=asr_payload,
            enable_keywords=True,
            enable_pinyin=True,
            enable_jev=monitor_enable_jev,
            strict_jev=monitor_strict_jev,
            jev_presets=monitor_jev_presets,
            enable_llm_review=monitor_enable_llm_review,
            scene=monitor_scene,
            alert_threshold=monitor_alert_threshold,
            webhook_url=monitor_webhook_url,
            source=monitor_source,
            job_id=monitor_job_id,
            tenant=monitor_tenant,
            keyword_categories=monitor_keyword_categories,
            save_alert=monitor_save_alert,
        )
        timings_ms["monitor"] = round((time.perf_counter() - mon_start) * 1000.0, 2)
        monitor_block = {
            "enabled": True,
            "risk_level": mon_res["risk_level"],
            "risk_score": mon_res["risk_score"],
            "categories": mon_res["categories"],
            "summary": mon_res["summary"],
            "reasons": mon_res["reasons"],
            "recommended_action": mon_res["recommended_action"],
            "keyword_hits": mon_res["keyword_hits"],
            "acoustic_features": mon_res["acoustic_features"],
            "jev_results": mon_res["jev_results"],
            "jev_degraded": mon_res["jev_degraded"],
            "llm_review": mon_res["llm_review"],
            "alert": mon_res["alert"],
        }

    timings_ms["total"] = round(
        asr_elapsed_ms + (time.perf_counter() - total_started) * 1000.0, 2
    )

    result = {
        "asr": asr_payload,
        "text_correction": text_correction_block,
        "translation": translation_block,
        "tts": tts_block,
        "monitor": monitor_block,
        "timings_ms": timings_ms,
    }
    return result, synthesized_bytes, synthesized_media_type
