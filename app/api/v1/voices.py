# -*- coding: utf-8 -*-
"""Voice Library & Dual-Speaker Dialogue Voice Extraction API (/v1/voices)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.security import validate_token
from app.services.voices import get_voice_service

from .common import (
    auth_error_response as _auth_error,
    parse_json_dict as _parse_metadata_json,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/voices", tags=["Voices & Extraction"])


def _request_tenant(request: Request) -> str:
    return str(getattr(request.state, "tenant", None) or "default")


class ConfirmExtractionRequest(BaseModel):
    speaker_label: str = Field(..., min_length=1, description="候选说话人标签，如 '说话人2'")
    name: str = Field(..., min_length=1, max_length=120, description="注册后的音色名称")
    role: str = Field(default="inmate", description="角色标签: inmate | officer | custom")
    language: str = Field(default="zh", description="主要语言代码")
    prompt_text: Optional[str] = Field(
        default=None, description="可选覆盖自动转写的参考文本"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="可选业务审计元数据（如 case_id/subject_id）"
    )


class UpdateVoiceRequest(BaseModel):
    name: Optional[str] = Field(
        default=None, min_length=1, max_length=120, description="可选修改音色名称"
    )
    role: Optional[str] = Field(
        default=None, description="可选修改角色标签: inmate | officer | custom"
    )
    prompt_text: Optional[str] = Field(
        default=None, max_length=1000, description="可选修正参考音频文本（与录音逐字一致可减少杂音）"
    )
    clean_audio: bool = Field(
        default=False, description="是否对已入库的旧参考音频执行幂等净化（去嗡声+降噪+归一化）"
    )


@router.post(
    "",
    status_code=201,
    summary="注册单人音色到音色库",
    description="上传 3~15 秒单人清晰语音注册音色；未填写 prompt_text 时自动调用 R2T2 转写。",
)
async def register_voice(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(..., min_length=1, max_length=120),
    role: str = Form(default="custom"),
    language: str = Form(default="zh"),
    prompt_text: Optional[str] = Form(default=None),
    metadata: Optional[str] = Form(default=None),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    try:
        meta_dict = _parse_metadata_json(metadata)
    except Exception as exc:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER", message=f"Invalid metadata JSON: {exc}"
            ),
            status_code=400,
        )

    try:
        record = await get_voice_service().register_voice(
            name=name,
            role=role,
            language=language,
            prompt_text=prompt_text,
            audio_file=file,
            tenant=_request_tenant(request),
            metadata=meta_dict,
        )
        return JSONResponse(content=record.to_public_dict(), status_code=201)
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Failed to register voice")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.get("", summary="列出已注册音色")
async def list_voices(
    request: Request,
    role: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    records = get_voice_service().list_voices(role=role, limit=limit, offset=offset)
    return {
        "voices": [r.to_public_dict() for r in records],
        "total": get_voice_service().count_voices(),
    }


@router.post(
    "/extract",
    summary="从双人谈话录音中自动提取目标音色（支持单声道混音语义角色识别）",
    description=(
        "输入民警与罪犯的谈话录音（支持单声道混音或双声道分轨），"
        "自动通过 Nemotron 帧级概率截取每人最纯净的 5~10 秒无重叠独白片段，"
        "并调用 Qwen4-25B-A3B 进行对话语义角色识别（区分 officer/inmate）。"
        "高置信度匹配且传入 auto_register_role 时自动入库；低置信度返回 needs_review 供人工试听确认。"
    ),
)
async def extract_voices_from_dialogue(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    auto_register_role: Optional[str] = Form(
        default=None,
        description="可选自动入库角色: inmate 或 officer；留空则仅返回候选片段待确认",
    ),
    register_name: Optional[str] = Form(
        default=None, description="自动入库时使用的音色名称"
    ),
    channel_mapping: Optional[str] = Form(
        default=None,
        description="可选双声道映射，如 'left:officer,right:inmate'；单声道录音无需填写",
    ),
    context_hint: str = Form(
        default="", description="可选谈话场景补充提示，辅助角色语义识别"
    ),
    metadata: Optional[str] = Form(
        default=None, description="可选审计元数据 JSON，如 {\"case_id\":\"...\",\"subject_id\":\"...\"}"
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

    try:
        meta_dict = _parse_metadata_json(metadata)
    except Exception as exc:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER", message=f"Invalid metadata JSON: {exc}"
            ),
            status_code=400,
        )

    try:
        record = await get_voice_service().extract_from_dialogue(
            audio_file=file,
            audio_address=audio_address,
            filename=file.filename if file is not None else None,
            auto_register_role=auto_register_role,
            register_name=register_name,
            channel_mapping=channel_mapping,
            context_hint=context_hint,
            tenant=_request_tenant(request),
            metadata=meta_dict,
        )
        return record.to_public_dict()
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Voice extraction from dialogue failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.get("/extract/{extract_id}", summary="查询谈话音色提取结果与候选列表")
async def get_extraction(request: Request, extract_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    record = get_voice_service().get_extraction(extract_id)
    if record is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Extraction not found: {extract_id}"
            ),
            status_code=404,
        )
    return record.to_public_dict()


@router.get(
    "/extract/{extract_id}/candidates/{speaker_label}/sample",
    summary="试听候选说话人的截取独白音频",
)
async def get_extraction_candidate_sample(
    request: Request, extract_id: str, speaker_label: str
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    sample_path = get_voice_service().get_candidate_sample_path(
        extract_id, speaker_label
    )
    if not sample_path or not os.path.isfile(sample_path):
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND",
                message=f"Candidate sample not found: {extract_id}/{speaker_label}",
            ),
            status_code=404,
        )
    return FileResponse(sample_path, media_type="audio/wav")


@router.post(
    "/extract/{extract_id}/confirm",
    summary="人工确认候选说话人并正式注册为音色",
)
async def confirm_extraction(
    request: Request, extract_id: str, body: ConfirmExtractionRequest
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    try:
        voice, extraction = await get_voice_service().confirm_extraction(
            extract_id,
            speaker_label=body.speaker_label,
            name=body.name,
            role=body.role,
            language=body.language,
            prompt_text=body.prompt_text,
            tenant=_request_tenant(request),
            metadata=body.metadata,
        )
        return {
            "voice": voice.to_public_dict(),
            "extraction": extraction.to_public_dict(),
        }
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Failed to confirm extraction %s", extract_id)
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.get("/{voice_id}", summary="查询单个音色详情")
async def get_voice(request: Request, voice_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    record = get_voice_service().get_voice(voice_id)
    if record is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Voice not found: {voice_id}"
            ),
            status_code=404,
        )
    return record.to_public_dict()


@router.get("/{voice_id}/sample", summary="试听已注册音色的参考音频")
async def get_voice_sample(request: Request, voice_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    record = get_voice_service().get_voice(voice_id)
    if record is None or not os.path.isfile(record.sample_path):
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Voice sample not found: {voice_id}"
            ),
            status_code=404,
        )
    return FileResponse(record.sample_path, media_type="audio/wav")


@router.patch("/{voice_id}", summary="编辑音色信息/参考文本或净化已有参考音频")
async def update_voice(request: Request, voice_id: str, body: UpdateVoiceRequest):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    try:
        record = await get_voice_service().update_voice(
            voice_id,
            name=body.name,
            role=body.role,
            prompt_text=body.prompt_text,
            clean_audio=body.clean_audio,
        )
        return record.to_public_dict()
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Failed to update voice %s", voice_id)
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.delete("/{voice_id}", summary="删除音色及其参考音频文件")
async def delete_voice(request: Request, voice_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    deleted = get_voice_service().delete_voice(voice_id)
    if deleted is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Voice not found: {voice_id}"
            ),
            status_code=404,
        )
    return {"deleted": True, "voice_id": deleted.voice_id}
