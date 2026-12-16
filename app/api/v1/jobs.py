# -*- coding: utf-8 -*-
"""异步离线长语音任务 API（基于内置 SQLite + 定时清理）"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from app.core.exceptions import APIException, create_error_response, get_http_status_code
from app.core.security import validate_token
from app.services.jobs import get_job_manager
from app.services.realtime.protocol import MAX_CONTEXT_CHARACTERS

from .openai_compatible import ResponseFormat

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/asr", tags=["Async Offline Jobs"])


def _auth_error() -> JSONResponse:
    return JSONResponse(
        content=create_error_response(
            error_code="AUTHENTICATION_FAILED",
            message="Invalid authentication",
        ),
        status_code=401,
    )


@router.post(
    "/jobs",
    status_code=202,
    summary="提交异步长语音转写任务",
    description="提交离线长语音转写任务（支持文件上传或 URL），立即返回 job_id，可轮询进度或配置 webhook_url 回调。",
)
async def create_job(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    enable_speaker_diarization: bool = Form(default=True),
    word_timestamps: bool = Form(default=False),
    hotwords: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: ResponseFormat = Form(default=ResponseFormat.VERBOSE_JSON),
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

    language_hint = (
        f"Languages: {language.strip()}"
        if language and language.strip() and language.strip().lower() != "auto"
        else ""
    )
    context = "\n".join(
        value.strip()
        for value in (language_hint, prompt or "", hotwords or "")
        if value.strip()
    )
    if len(context) > MAX_CONTEXT_CHARACTERS:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message=f"Combined prompt and hotwords exceed {MAX_CONTEXT_CHARACTERS} characters",
            ),
            status_code=400,
        )

    if webhook_url and not webhook_url.startswith(("http://", "https://")):
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="webhook_url must start with http:// or https://",
            ),
            status_code=400,
        )

    try:
        record = await get_job_manager().submit_job(
            audio_file=file,
            audio_address=audio_address,
            filename=file.filename if file is not None else None,
            hotwords=context,
            enable_speaker_diarization=enable_speaker_diarization,
            word_timestamps=word_timestamps,
            response_format=response_format,
            language=language,
            webhook_url=webhook_url,
        )
        return JSONResponse(content=record.to_public_dict(), status_code=202)
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Failed to submit async ASR job")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.get("/jobs", summary="查询异步任务列表")
async def list_jobs(
    request: Request,
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    manager = get_job_manager()
    records = manager.list_jobs(status=status, limit=limit, offset=offset)
    return {
        "jobs": [record.to_public_dict() for record in records],
        "stats": manager.stats(),
    }


@router.get("/jobs/{job_id}", summary="查询异步任务进度与结果")
async def get_job(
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


@router.delete("/jobs/{job_id}", summary="取消或删除异步任务")
async def delete_job(request: Request, job_id: str):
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


@router.post("/jobs/cleanup", summary="手动触发过期任务与结果文件清理")
async def trigger_cleanup(request: Request):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    return get_job_manager().run_cleanup_once()
