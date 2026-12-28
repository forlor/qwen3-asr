# -*- coding: utf-8 -*-
"""Composable One-Shot Offline & Async Pipeline APIs (ASR + optional Translation + optional TTS)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from typing import Literal, Optional
from urllib.parse import quote

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.executor import run_sync
from app.core.security import validate_token
from app.services.asr.offline_transcription_service import (
    OfflineTranscriptionOptions,
    get_offline_transcription_service,
)
from app.services.jobs import get_job_manager
from app.services.pipeline import resolve_direction_langs, run_post_asr_pipeline
from app.services.translation import get_translation_service
from app.services.tts import get_tts_service
from app.services.voices import get_voice_service
from app.utils.audio import (
    cleanup_temp_file,
    generate_temp_audio_path,
    save_upload_file_to_temp_file,
)

from .common import (
    auth_error_response as _auth_error,
    build_asr_context,
    invalid_param_response,
    parse_json_dict,
    prepare_prompt_wav_24k as _prepare_prompt_wav_24k,
    validate_webhook_url,
)
from .openai_compatible import ResponseFormat, build_transcription_payload

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/pipeline", tags=["Composable Pipeline"])


def _parse_glossary(raw: Optional[str]) -> dict[str, str]:
    parsed = parse_json_dict(raw, field_name="translation_glossary")
    return {str(k): str(v) for k, v in parsed.items()}


@router.post(
    "/offline",
    summary="同步离线一站式组合接口（ASR + 可选翻译 + 可选 TTS）",
    description=(
        "一次请求完成：音频转写（ASR）→ 按需中英互译（enable_translation=true）→ 按需语音合成/音色克隆（enable_tts=true）。\n"
        "支持 4 种组合：纯 ASR / ASR+翻译 / ASR+TTS / ASR+翻译+TTS。\n"
        "return_mode='json' 返回完整结构化 JSON（含 asr、translation、tts.audio_base64、timings_ms）；"
        "return_mode='audio'（需 enable_tts=true）直接返回合成后的二进制音频流。"
    ),
)
async def pipeline_offline(
    request: Request,
    # 1. 音频输入（二选一）
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    # 2. ASR 参数
    language: Optional[str] = Form(default=None),
    enable_speaker_diarization: bool = Form(default=True),
    word_timestamps: bool = Form(default=False),
    hotwords: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    enable_text_correction: bool = Form(
        default=False, description="是否开启大模型对话上下文语义纠错（纠偏同音别字/方言/专有名词）"
    ),
    # 3. 翻译开关与参数
    enable_translation: bool = Form(
        default=False, description="是否开启翻译（默认 false）"
    ),
    translation_direction: Literal["auto", "zh2en", "en2zh"] = Form(
        default="auto", description="翻译方向：auto / zh2en / en2zh"
    ),
    translation_glossary: Optional[str] = Form(
        default=None, description="可选术语表 JSON 字符串，如 {\"监区\":\"ward\"}"
    ),
    translation_context: str = Form(
        default="", description="可选翻译领域上下文提示"
    ),
    translate_segments: bool = Form(
        default=True, description="是否同时按分段输出双语 segments"
    ),
    # 4. TTS 开关与参数
    enable_tts: bool = Form(default=False, description="是否开启 TTS 语音合成（默认 false）"),
    tts_source: Literal["auto", "translated", "asr"] = Form(
        default="auto",
        description="TTS 文本来源：auto（开翻译时合成译文，否则合成原文）/ translated / asr",
    ),
    tts_voice: Optional[str] = Form(
        default=None, description="音色库 voice_id（未传时优先使用 tts_prompt_audio 或服务端默认音色）"
    ),
    tts_prompt_audio: Optional[UploadFile] = File(
        default=None, description="可选一次性参考音频，免入库直接零样本音色克隆"
    ),
    tts_prompt_text: Optional[str] = Form(
        default=None, description="可选参考音频文本（使用 tts_instruct 时可留空）"
    ),
    tts_instruct: str = Form(
        default="", description="可选控制提示词（留空走 zero-shot 原声语气；需换方言/强情绪时才填）"
    ),
    tts_speed: float = Form(default=1.0, ge=0.5, le=2.0),
    tts_auto_prosody: bool = Form(
        default=False, description="是否结合文本语义自动加 [breath]/[sigh]/<strong> 微动作标签"
    ),
    tts_response_format: Literal["wav", "mp3", "pcm"] = Form(default="wav"),
    # 5. 智能语音监测与风险研判开关与参数
    enable_monitor: bool = Form(
        default=False, description="是否开启智能语音监测与风险研判（敏感词 + 声学特征 + Jev + 预警）"
    ),
    monitor_enable_jev: bool = Form(default=True),
    monitor_enable_llm_review: bool = Form(default=False),
    monitor_scene: Literal["general", "dorm", "interview", "family_call"] = Form(
        default="general"
    ),
    monitor_alert_threshold: Literal["low", "medium", "high", "critical"] = Form(
        default="medium"
    ),
    monitor_webhook_url: Optional[str] = Form(default=None),
    # 6. 返回模式
    return_mode: Literal["json", "audio"] = Form(
        default="json",
        description="返回模式：json（完整结构化结果）/ audio（直接返回合成音频流，需 enable_tts=true）",
    ),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    if not file and not audio_address:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="必须提供 file（上传文件）或 audio_address（音频 URL）其中之一",
            ),
            status_code=400,
        )

    if return_mode == "audio" and not enable_tts:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="return_mode='audio' requires enable_tts=true",
            ),
            status_code=400,
        )

    if enable_tts and tts_source == "translated" and not enable_translation:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="tts_source='translated' requires enable_translation=true",
            ),
            status_code=400,
        )

    context, ctx_err = build_asr_context(language, prompt, hotwords)
    if ctx_err is not None:
        return ctx_err

    if enable_monitor:
        mon_wh_err = validate_webhook_url(monitor_webhook_url)
        if mon_wh_err is not None:
            return mon_wh_err

    try:
        glossary_dict = _parse_glossary(translation_glossary)
        resolve_direction_langs(translation_direction)
    except Exception as exc:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER", message=str(exc)
            ),
            status_code=400,
        )

    # Pre-validate downstream services before burning GPU time on ASR.
    if (enable_translation or enable_text_correction) and not get_translation_service().is_configured:
        return JSONResponse(
            content=create_error_response(
                error_code="SERVICE_UNAVAILABLE",
                message="LLM/Translation backend not configured (set TRANSLATION_API_BASE)",
            ),
            status_code=503,
        )
    if enable_tts:
        if not get_tts_service().is_configured:
            return JSONResponse(
                content=create_error_response(
                    error_code="SERVICE_UNAVAILABLE",
                    message="TTS service is not enabled (set ENABLE_TTS=true)",
                ),
                status_code=503,
            )
        if tts_prompt_audio is None:
            try:
                get_voice_service().resolve_voice(tts_voice)
            except APIException as exc:
                return JSONResponse(
                    content=exc.to_dict(),
                    status_code=get_http_status_code(exc.status_code),
                )

    cleanup_paths: list[str] = []
    try:
        prompt_wav_path: Optional[str] = None
        if enable_tts and tts_prompt_audio is not None:
            raw_prompt, _ = await save_upload_file_to_temp_file(tts_prompt_audio)
            cleanup_paths.append(raw_prompt)
            try:
                prompt_wav_path = await run_sync(_prepare_prompt_wav_24k, raw_prompt)
                cleanup_paths.append(prompt_wav_path)
            except Exception:
                prompt_wav_path = raw_prompt

        monitor_audio_path: Optional[str] = None
        if enable_monitor:
            monitor_audio_path = generate_temp_audio_path(
                prefix="pipe_mon", suffix=".wav"
            )
            cleanup_paths.append(monitor_audio_path)

        asr_started = time.perf_counter()
        transcription_service = get_offline_transcription_service()
        inference_task = await transcription_service.start_transcription(
            audio_data=None,
            audio_file=file,
            filename=file.filename if file is not None else None,
            audio_address=audio_address,
            options=OfflineTranscriptionOptions(
                sample_rate=16000,
                hotwords=context,
                enable_speaker_diarization=enable_speaker_diarization,
                word_timestamps=word_timestamps,
                task_id=f"pipe-{int(time.time() * 1000)}",
                retain_normalized_path=monitor_audio_path,
            ),
        )
        asr_result = await inference_task
        asr_elapsed_ms = (time.perf_counter() - asr_started) * 1000.0

        asr_payload, _, _ = build_transcription_payload(
            response_format=ResponseFormat.VERBOSE_JSON,
            asr_result=asr_result,
            audio_duration=asr_result.duration,
            language=language,
        )

        effective_monitor_audio = (
            monitor_audio_path
            if monitor_audio_path and os.path.isfile(monitor_audio_path)
            else None
        )
        result, audio_bytes, media_type = await run_post_asr_pipeline(
            asr_payload=asr_payload,
            asr_elapsed_ms=asr_elapsed_ms,
            audio_path=effective_monitor_audio,
            enable_translation=enable_translation,
            translation_direction=translation_direction,
            translation_glossary=glossary_dict,
            translation_context=translation_context,
            translate_segments=translate_segments,
            enable_text_correction=enable_text_correction,
            text_correction_scene=monitor_scene if enable_monitor else "general",
            text_correction_hotwords=hotwords or "",
            enable_tts=enable_tts,
            tts_source=tts_source,
            tts_voice=tts_voice,
            tts_prompt_wav_path=prompt_wav_path,
            tts_prompt_text=tts_prompt_text or "",
            tts_instruct=tts_instruct,
            tts_speed=tts_speed,
            tts_auto_prosody=tts_auto_prosody,
            tts_response_format=tts_response_format,
            enable_monitor=enable_monitor,
            monitor_enable_jev=monitor_enable_jev,
            monitor_enable_llm_review=monitor_enable_llm_review,
            monitor_scene=monitor_scene,
            monitor_alert_threshold=monitor_alert_threshold,
            monitor_webhook_url=monitor_webhook_url,
            monitor_source="offline",
            include_audio_base64=(return_mode == "json"),
        )

        if return_mode == "audio":
            headers = {
                "X-Audio-Sample-Rate": str(result["tts"].get("sample_rate", 24000)),
                "X-Voice-ID": str(result["tts"].get("voice", "")),
                "X-ASR-Text": quote(str(asr_payload.get("text", ""))[:500]),
            }
            if enable_translation:
                headers["X-Translated-Text"] = quote(
                    str(result["translation"].get("translated_text", ""))[:500]
                )
            return Response(
                content=audio_bytes or b"",
                media_type=media_type or "audio/wav",
                headers=headers,
            )

        return result
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Composable offline pipeline failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )
    finally:
        for path in cleanup_paths:
            cleanup_temp_file(path)


@router.post(
    "/jobs",
    status_code=202,
    summary="提交异步长语音一站式组合任务（ASR + 可选翻译 + 可选 TTS + Webhook）",
    description=(
        "适合长音频/视频文件：立即返回 202 与 job_id，后台依次执行 ASR → 翻译（可选）→ TTS（可选），"
        "可通过轮询 GET /v1/pipeline/jobs/{job_id} 或 webhook_url 获取结构化结果，"
        "合成音频通过 GET /v1/pipeline/jobs/{job_id}/audio 下载播放。"
    ),
)
async def create_pipeline_job(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    enable_speaker_diarization: bool = Form(default=True),
    word_timestamps: bool = Form(default=False),
    hotwords: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    enable_text_correction: bool = Form(default=False),
    enable_translation: bool = Form(default=False),
    translation_direction: Literal["auto", "zh2en", "en2zh"] = Form(default="auto"),
    translation_glossary: Optional[str] = Form(default=None),
    translation_context: str = Form(default=""),
    translate_segments: bool = Form(default=True),
    enable_tts: bool = Form(default=False),
    tts_source: Literal["auto", "translated", "asr"] = Form(default="auto"),
    tts_voice: Optional[str] = Form(default=None),
    tts_prompt_audio: Optional[UploadFile] = File(default=None),
    tts_prompt_text: Optional[str] = Form(default=None),
    tts_instruct: str = Form(default=""),
    tts_speed: float = Form(default=1.0, ge=0.5, le=2.0),
    tts_auto_prosody: bool = Form(default=False),
    tts_response_format: Literal["wav", "mp3", "pcm"] = Form(default="wav"),
    enable_monitor: bool = Form(default=False),
    monitor_enable_jev: bool = Form(default=True),
    monitor_enable_llm_review: bool = Form(default=False),
    monitor_scene: Literal["general", "dorm", "interview", "family_call"] = Form(
        default="general"
    ),
    monitor_alert_threshold: Literal["low", "medium", "high", "critical"] = Form(
        default="medium"
    ),
    monitor_webhook_url: Optional[str] = Form(default=None),
    webhook_url: Optional[str] = Form(default=None),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    if not file and not audio_address:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="必须提供 file（上传文件）或 audio_address（音频 URL）其中之一",
            ),
            status_code=400,
        )

    if enable_tts and tts_source == "translated" and not enable_translation:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="tts_source='translated' requires enable_translation=true",
            ),
            status_code=400,
        )

    context, ctx_err = build_asr_context(language, prompt, hotwords)
    if ctx_err is not None:
        return ctx_err

    if enable_monitor:
        mon_wh_err = validate_webhook_url(monitor_webhook_url)
        if mon_wh_err is not None:
            return mon_wh_err

    webhook_err = validate_webhook_url(webhook_url)
    if webhook_err is not None:
        return webhook_err

    try:
        glossary_dict = _parse_glossary(translation_glossary)
        resolve_direction_langs(translation_direction)
    except Exception as exc:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER", message=str(exc)
            ),
            status_code=400,
        )

    if (enable_translation or enable_text_correction) and not get_translation_service().is_configured:
        return JSONResponse(
            content=create_error_response(
                error_code="SERVICE_UNAVAILABLE",
                message="LLM/Translation backend not configured (set TRANSLATION_API_BASE)",
            ),
            status_code=503,
        )
    if enable_tts:
        if not get_tts_service().is_configured:
            return JSONResponse(
                content=create_error_response(
                    error_code="SERVICE_UNAVAILABLE",
                    message="TTS service is not enabled (set ENABLE_TTS=true)",
                ),
                status_code=503,
            )
        if tts_prompt_audio is None:
            try:
                get_voice_service().resolve_voice(tts_voice)
            except APIException as exc:
                return JSONResponse(
                    content=exc.to_dict(),
                    status_code=get_http_status_code(exc.status_code),
                )

    pipeline_cfg = {
        "enable_text_correction": enable_text_correction,
        "enable_translation": enable_translation,
        "translation_direction": translation_direction,
        "translation_glossary": glossary_dict,
        "translation_context": translation_context,
        "translate_segments": translate_segments,
        "enable_tts": enable_tts,
        "tts_source": tts_source,
        "tts_voice": tts_voice,
        "tts_prompt_text": tts_prompt_text or "",
        "tts_instruct": tts_instruct,
        "tts_speed": tts_speed,
        "tts_auto_prosody": tts_auto_prosody,
        "tts_response_format": tts_response_format,
        "enable_monitor": enable_monitor,
        "monitor_enable_jev": monitor_enable_jev,
        "monitor_enable_llm_review": monitor_enable_llm_review,
        "monitor_scene": monitor_scene,
        "monitor_alert_threshold": monitor_alert_threshold,
        "monitor_webhook_url": monitor_webhook_url,
    }

    try:
        record = await get_job_manager().submit_job(
            audio_file=file,
            audio_address=audio_address,
            filename=file.filename if file is not None else None,
            hotwords=context,
            enable_speaker_diarization=enable_speaker_diarization,
            word_timestamps=word_timestamps,
            response_format=ResponseFormat.VERBOSE_JSON,
            language=language,
            webhook_url=webhook_url,
            pipeline=pipeline_cfg,
            tts_prompt_audio=tts_prompt_audio if enable_tts else None,
        )
        return JSONResponse(content=record.to_public_dict(), status_code=202)
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Failed to submit async pipeline job")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.get("/jobs/{job_id}", summary="查询异步组合任务进度与结果")
async def get_pipeline_job(
    request: Request,
    job_id: str,
    include_result: bool = Query(default=True),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    manager = get_job_manager()
    record = manager.get_job(job_id)
    if record is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Job not found: {job_id}"
            ),
            status_code=404,
        )
    body = record.to_public_dict()
    if include_result and record.status == "completed":
        body["result"] = manager.load_result(record)
    return body


@router.get("/jobs/{job_id}/audio", summary="下载或播放异步组合任务生成的 TTS 音频")
async def get_pipeline_job_audio(request: Request, job_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    manager = get_job_manager()
    record = manager.get_job(job_id)
    if record is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Job not found: {job_id}"
            ),
            status_code=404,
        )
    audio_info = manager.get_job_audio_path(job_id)
    if audio_info is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND",
                message=f"No synthesized TTS audio found for job: {job_id}",
            ),
            status_code=404,
        )
    audio_path, media_type = audio_info
    return FileResponse(audio_path, media_type=media_type)


@router.delete("/jobs/{job_id}", summary="取消或删除异步组合任务")
async def delete_pipeline_job(request: Request, job_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    outcome = await get_job_manager().cancel_or_delete_job(job_id)
    if outcome is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Job not found: {job_id}"
            ),
            status_code=404,
        )
    return outcome
