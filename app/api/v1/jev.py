# -*- coding: utf-8 -*-
"""Standalone Qwen-Audio-3.1-Jev audio decision APIs."""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.executor import run_sync
from app.core.security import validate_token
from app.services.jev import (
    DEFAULT_MONITOR_PRESETS,
    JevTaskSpec,
    get_jev_service,
    list_presets,
)
from app.utils.audio import (
    cleanup_temp_file,
    download_audio_to_temp_file,
    save_upload_file_to_temp_file,
)

from .common import auth_error_response, invalid_param_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/audio/jev", tags=["Jev Audio Decision"])


def _parse_presets_field(raw: Optional[str]) -> list[str]:
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("presets must be a JSON array or comma-separated string")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_tasks_field(raw: Optional[str]) -> list[JevTaskSpec]:
    if not raw or not raw.strip():
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("tasks must be a JSON array of JevTaskSpec objects")
    return [JevTaskSpec.model_validate(item) for item in parsed]


@router.get("/presets", summary="查询内置 Qwen-Audio-Jev 研判预设列表")
async def get_jev_presets(request: Request):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    return {
        "presets": list_presets(),
        "default_monitor_presets": DEFAULT_MONITOR_PRESETS,
    }


@router.post(
    "",
    summary="通用 Qwen-Audio-Jev 音频研判（支持 noul / choice / score 与内置预设）",
)
async def jev_decide(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    presets: Optional[str] = Form(
        default=None,
        description="内置预设名称（逗号分隔或 JSON 数组），不传且 tasks 为空时默认运行全部监测预设",
    ),
    tasks: Optional[str] = Form(
        default=None,
        description="自定义研判任务 JSON 数组，每项含 id/task(noul|choice|score)/question/choices/criteria/score_values",
    ),
):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()

    if file is None and not (audio_address and audio_address.strip()):
        return invalid_param_response("必须提供 file（上传音频）或 audio_address（音频 URL）")

    try:
        preset_list = _parse_presets_field(presets)
        task_list = _parse_tasks_field(tasks)
    except Exception as exc:
        return invalid_param_response(f"Invalid presets/tasks parameter: {exc}")

    if not preset_list and not task_list:
        preset_list = list(DEFAULT_MONITOR_PRESETS)

    jev_service = get_jev_service()
    if not jev_service.is_configured:
        return JSONResponse(
            content=create_error_response(
                error_code="SERVICE_UNAVAILABLE",
                message="Jev service is not enabled or JEV_URL is not configured (set ENABLE_JEV=true or JEV_URL)",
            ),
            status_code=503,
        )

    temp_path: Optional[str] = None
    try:
        if file is not None:
            temp_path, _ = await save_upload_file_to_temp_file(file)
        else:
            assert audio_address is not None
            temp_path = await run_sync(
                download_audio_to_temp_file, audio_address.strip()
            )
        return await jev_service.decide_file(
            audio_path=temp_path,
            tasks=task_list,
            presets=preset_list,
        )
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Jev decision endpoint failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)
