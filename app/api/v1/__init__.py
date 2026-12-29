# -*- coding: utf-8 -*-
"""API v1版本路由"""

import os
import time
from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from ...core.config import settings
from ...core.device import detect_device
from ...core.exceptions import AuthenticationException
from ...core.metrics import get_metrics
from ...core.security import validate_token
from ...services.asr.runtime import get_runtime_router
from ...services.jev import get_jev_service
from ...services.jobs import get_job_manager
from ...services.monitor import get_monitor_service
from ...services.translation import get_translation_service
from ...services.tts import get_tts_service
from ...services.voices import get_voice_service
from .realtime import router as realtime_router
from .openai_compatible import router as openai_router
from .jobs import router as jobs_router
from .translate import router as translate_router
from .tts import router as tts_router
from .voices import router as voices_router
from .pipeline import router as pipeline_router
from .jev import router as jev_router
from .monitor import router as monitor_router
from .demo import router as demo_router

api_router = APIRouter()

# R2T2 native WebSocket.
api_router.include_router(realtime_router)

# OpenAI 兼容 API
api_router.include_router(openai_router)

# 离线异步任务队列 API
api_router.include_router(jobs_router)

# 中英互译 API（外接 OpenAI 兼容大模型，如 Qwen4-25B-A3B）
api_router.include_router(translate_router)

# TTS 语音合成与音色克隆 API（Fun-CosyVoice3-0.5B-2512）
api_router.include_router(tts_router)

# 音色库与双人谈话音色提取 API
api_router.include_router(voices_router)

# 离线/异步可组合一站式流水线 API（ASR + 可选翻译 + 可选 TTS + 可选监测）
api_router.include_router(pipeline_router)

# Qwen-Audio-3.1-Jev 音频研判 API
api_router.include_router(jev_router)

# 智能语音监测与风险研判 API
api_router.include_router(monitor_router)

# 实时语音监测与风险研判可视化 Demo 页面
api_router.include_router(demo_router)


def _safe_job_stats() -> dict[str, int]:
    try:
        return get_job_manager().stats()
    except Exception:
        return {}


@api_router.get("/health", summary="服务健康检查")
async def health(request: Request):
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "health")
    try:
        # Readiness must not wait for a busy offline inference slot.
        runtime_router = get_runtime_router()
        loaded_models = runtime_router.get_loaded_model_ids()
        model_loaded = runtime_router.resolve_model_id(None) in loaded_models
        mem = runtime_router.get_memory_usage()
        return {
            "status": "healthy" if model_loaded else "unhealthy",
            "model_loaded": model_loaded,
            "device": detect_device(settings.DEVICE) if model_loaded else "unknown",
            "version": settings.APP_VERSION,
            "message": (
                "ASR service is running normally"
                if model_loaded
                else "ASR model not loaded"
            ),
            "loaded_models": loaded_models,
            "memory_usage": mem.get("gpu_memory"),
            "offline_active_requests": mem.get("active_offline_requests", 0),
            "offline_max_concurrent": mem.get("max_concurrent_offline", 1),
        }
    except Exception as e:
        return {
            "status": "error",
            "model_loaded": False,
            "device": "unknown",
            "version": settings.APP_VERSION,
            "message": str(e),
        }


@api_router.get("/metrics", summary="Prometheus 监控指标")
async def metrics(request: Request):
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "metrics")
    runtime_router = get_runtime_router()
    mem = runtime_router.get_memory_usage()
    body = get_metrics().render_prometheus(
        offline_active=int(mem.get("active_offline_requests", 0)),
        offline_max=int(mem.get("max_concurrent_offline", 1)),
        job_stats=_safe_job_stats(),
    )
    return PlainTextResponse(
        content=body, media_type="text/plain; version=0.0.4; charset=utf-8"
    )


_TTS_HEALTH_CACHE: tuple[float, dict[str, object]] = (0.0, {"ready": False, "configured": False})
_TTS_HEALTH_TTL_SEC = 2.0
_JEV_HEALTH_CACHE: tuple[float, dict[str, object]] = (0.0, {"ready": False, "configured": False})
_JEV_HEALTH_TTL_SEC = 2.0


async def _cached_tts_health() -> dict[str, object]:
    global _TTS_HEALTH_CACHE
    tts_svc = get_tts_service()
    if not (settings.ENABLE_TTS or tts_svc.is_configured):
        return {"ready": False, "configured": False}
    now = time.monotonic()
    cached_at, cached_val = _TTS_HEALTH_CACHE
    if (now - cached_at) < _TTS_HEALTH_TTL_SEC:
        return cached_val
    fresh = await tts_svc.health()
    _TTS_HEALTH_CACHE = (now, fresh)
    return fresh


async def _cached_jev_health() -> dict[str, object]:
    global _JEV_HEALTH_CACHE
    jev_svc = get_jev_service()
    if not (settings.ENABLE_JEV or jev_svc.is_configured):
        return {"ready": False, "configured": False}
    now = time.monotonic()
    cached_at, cached_val = _JEV_HEALTH_CACHE
    if (now - cached_at) < _JEV_HEALTH_TTL_SEC:
        return cached_val
    fresh = await jev_svc.health()
    _JEV_HEALTH_CACHE = (now, fresh)
    return fresh


@api_router.get("/v1/status", summary="底座运行状态总览")
async def service_status(request: Request):
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "status")
    runtime_router = get_runtime_router()
    mem = runtime_router.get_memory_usage()
    tts_health = await _cached_tts_health()
    jev_health = await _cached_jev_health()
    try:
        voices_count = get_voice_service().count_voices()
    except Exception:
        voices_count = 0
    try:
        monitor_summary = get_monitor_service().status_summary()
    except Exception:
        monitor_summary = {"keywords_count": 0, "pending_alerts": 0}
    try:
        from ...utils.speaker_diarizer import get_speaker_diarizer

        spk_ready = bool(get_speaker_diarizer().is_ready)
    except Exception:
        spk_ready = False
    spk_available = spk_ready or os.path.isdir(settings.NEMOTRON_MODEL_PATH)
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.DEVICE,
        "vad_mode": settings.REALTIME_VAD_MODE,
        "realtime_max_session_seconds": settings.REALTIME_MAX_SESSION_SECONDS,
        "asr_default_hotwords": settings.ASR_DEFAULT_HOTWORDS,
        "offline_no_diarization_segmenter": settings.OFFLINE_NO_DIARIZATION_SEGMENTER,
        "loaded_models": runtime_router.get_loaded_model_ids(),
        "gpu_memory": mem.get("gpu_memory"),
        "speaker_diarization_ready": spk_ready,
        "speaker_diarization_available": spk_available,
        "translation_configured": get_translation_service().is_configured,
        "translation_model": settings.TRANSLATION_MODEL,
        "tts_enabled": settings.ENABLE_TTS,
        "tts_ready": bool(tts_health.get("ready")),
        "voices_count": voices_count,
        "jev_enabled": settings.ENABLE_JEV,
        "jev_ready": bool(jev_health.get("ready")),
        "monitor_keywords_count": int(monitor_summary.get("keywords_count", 0)),
        "monitor_pending_alerts": int(monitor_summary.get("pending_alerts", 0)),
        "metrics": get_metrics().snapshot(
            offline_active=int(mem.get("active_offline_requests", 0)),
            offline_max=int(mem.get("max_concurrent_offline", 1)),
            job_stats=_safe_job_stats(),
        ),
    }

