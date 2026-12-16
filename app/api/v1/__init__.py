# -*- coding: utf-8 -*-
"""API v1版本路由"""

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from ...core.config import settings
from ...core.device import detect_device
from ...core.exceptions import AuthenticationException
from ...core.metrics import get_metrics
from ...core.security import validate_token
from ...services.asr.runtime import get_runtime_router
from ...services.jobs import get_job_manager
from .realtime import router as realtime_router
from .openai_compatible import router as openai_router
from .jobs import router as jobs_router

api_router = APIRouter()

# R2T2 native WebSocket.
api_router.include_router(realtime_router)

# OpenAI 兼容 API
api_router.include_router(openai_router)

# 离线异步任务队列 API
api_router.include_router(jobs_router)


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


@api_router.get("/v1/status", summary="底座运行状态总览")
async def service_status(request: Request):
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "status")
    runtime_router = get_runtime_router()
    mem = runtime_router.get_memory_usage()
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.DEVICE,
        "vad_mode": settings.REALTIME_VAD_MODE,
        "realtime_max_session_seconds": settings.REALTIME_MAX_SESSION_SECONDS,
        "offline_no_diarization_segmenter": settings.OFFLINE_NO_DIARIZATION_SEGMENTER,
        "loaded_models": runtime_router.get_loaded_model_ids(),
        "gpu_memory": mem.get("gpu_memory"),
        "metrics": get_metrics().snapshot(
            offline_active=int(mem.get("active_offline_requests", 0)),
            offline_max=int(mem.get("max_concurrent_offline", 1)),
            job_stats=_safe_job_stats(),
        ),
    }

