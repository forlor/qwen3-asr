# -*- coding: utf-8 -*-
"""Intelligent Audio Monitoring & Risk Assessment APIs (/v1/monitor/*)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Literal, Optional

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.executor import run_sync
from app.core.security import extract_bearer_token, resolve_tenant, validate_token
from app.services.monitor import get_monitor_service
from app.utils.audio import (
    cleanup_temp_file,
    download_audio_to_temp_file,
    save_upload_file_to_temp_file,
)

from .common import (
    auth_error_response,
    invalid_param_response,
    parse_json_dict,
    validate_webhook_url,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/monitor", tags=["Intelligent Audio Monitor"])


class KeywordItemPayload(BaseModel):
    word: str = Field(..., min_length=1, max_length=100)
    category: str = Field(default="custom", max_length=64)
    severity: Literal["low", "medium", "high", "critical"] = Field(default="high")
    match_mode: Literal["exact", "pinyin", "both"] = Field(default="both")
    enabled: bool = Field(default=True)
    description: str = Field(default="", max_length=300)


class KeywordScanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100000)
    categories: Optional[list[str]] = Field(default=None)
    enable_pinyin: bool = Field(default=True)


class AlertAckRequest(BaseModel):
    status: Literal["pending", "acknowledged", "resolved", "false_positive"] = Field(
        default="acknowledged"
    )
    operator: str = Field(default="", max_length=128)
    note: str = Field(default="", max_length=1000)


def _parse_csv_or_json_list(raw: Optional[str]) -> Optional[list[str]]:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array or comma-separated string")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [p.strip() for p in text.split(",") if p.strip()]


@router.post(
    "/analyze",
    summary="全闭环离线语音监测与风险研判（转写 + 敏感词 + 声学特征 + Jev + 融合 + 预警留痕）",
)
async def monitor_analyze(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    audio_address: Optional[str] = Form(default=None),
    language: str = Form(default="auto"),
    enable_speaker_diarization: bool = Form(default=True),
    enable_keywords: bool = Form(default=True),
    enable_pinyin: bool = Form(default=True),
    enable_jev: bool = Form(default=True),
    strict_jev: bool = Form(default=False),
    jev_presets: Optional[str] = Form(default=None),
    enable_text_correction: bool = Form(default=False),
    enable_llm_review: bool = Form(default=False),
    scene: Literal["general", "dorm", "interview", "family_call"] = Form(default="general"),
    alert_threshold: Literal["low", "medium", "high", "critical"] = Form(
        default="medium"
    ),
    webhook_url: Optional[str] = Form(default=None),
    keyword_categories: Optional[str] = Form(default=None),
    save_alert: bool = Form(default=True),
    session_id: Optional[str] = Form(default=None),
    metadata: Optional[str] = Form(default=None),
):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()

    if file is None and not (audio_address and audio_address.strip()):
        return invalid_param_response("必须提供 file（上传音频）或 audio_address（音频 URL）")

    wh_err = validate_webhook_url(webhook_url)
    if wh_err is not None:
        return wh_err

    try:
        presets_list = _parse_csv_or_json_list(jev_presets)
        categories_list = _parse_csv_or_json_list(keyword_categories)
        meta_dict = parse_json_dict(metadata, field_name="metadata")
    except Exception as exc:
        return invalid_param_response(str(exc))

    tenant = resolve_tenant(extract_bearer_token(request)) or "default"
    temp_path: Optional[str] = None
    try:
        if file is not None:
            temp_path, _ = await save_upload_file_to_temp_file(file)
        else:
            assert audio_address is not None
            temp_path = await run_sync(
                download_audio_to_temp_file, audio_address.strip()
            )

        return await get_monitor_service().analyze_audio(
            temp_path,
            language=language,
            enable_diarization=enable_speaker_diarization,
            enable_keywords=enable_keywords,
            enable_pinyin=enable_pinyin,
            enable_jev=enable_jev,
            strict_jev=strict_jev,
            jev_presets=presets_list,
            enable_text_correction=enable_text_correction,
            enable_llm_review=enable_llm_review,
            scene=scene,
            alert_threshold=alert_threshold,
            webhook_url=webhook_url,
            source="standalone",
            session_id=session_id,
            tenant=tenant,
            keyword_categories=categories_list,
            save_alert=save_alert,
            metadata=meta_dict,
        )
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Monitor analyze failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)


@router.get("/keywords", summary="查询敏感词库列表")
async def list_keywords(
    request: Request,
    category: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    enabled_only: bool = Query(default=False),
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    svc = get_monitor_service()
    items = svc.list_keywords(
        category=category,
        severity=severity,
        enabled_only=enabled_only,
        limit=limit,
        offset=offset,
    )
    return {"total": len(items), "items": items}


@router.post("/keywords", summary="新增或批量更新敏感词（自动热加载）")
async def upsert_keywords(request: Request):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    try:
        body = await request.json()
    except Exception:
        return invalid_param_response("Request body must be valid JSON")

    raw_items: list[Any]
    if isinstance(body, list):
        raw_items = body
    elif isinstance(body, dict) and isinstance(body.get("items"), list):
        raw_items = body["items"]
    elif isinstance(body, dict):
        raw_items = [body]
    else:
        return invalid_param_response("Expected a keyword object or {items: [...]}")

    if not raw_items:
        return invalid_param_response("At least one keyword item is required")

    try:
        validated = [KeywordItemPayload.model_validate(item).model_dump() for item in raw_items]
        tenant = resolve_tenant(extract_bearer_token(request)) or "default"
        saved = get_monitor_service().upsert_keywords(validated, tenant=tenant)
        return {"count": len(saved), "items": saved}
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        return invalid_param_response(str(exc))


@router.delete("/keywords/{keyword_id}", summary="删除敏感词（自动热加载）")
async def delete_keyword(request: Request, keyword_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    deleted = get_monitor_service().delete_keyword(keyword_id)
    if deleted is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Keyword not found: {keyword_id}"
            ),
            status_code=404,
        )
    return {"deleted": True, "keyword": deleted}


@router.post("/keywords/scan", summary="在线测试文本敏感词（精确+同音模糊扫描）")
async def scan_keywords(request: Request, body: KeywordScanRequest):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    cats = set(body.categories) if body.categories else None
    hits = get_monitor_service().scan_text(
        body.text, categories=cats, enable_pinyin=body.enable_pinyin
    )
    return {"count": len(hits), "hits": hits}


@router.get("/alerts", summary="查询历史风险预警记录列表")
async def list_alerts(
    request: Request,
    status: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    svc = get_monitor_service()
    items = svc.list_alerts(
        status=status,
        risk_level=risk_level,
        source=source,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return {
        "total": len(items),
        "summary": svc.status_summary(),
        "items": items,
    }


@router.get("/alerts/{alert_id}", summary="查询单条风险预警详情")
async def get_alert(request: Request, alert_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    record = get_monitor_service().get_alert(alert_id)
    if record is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Alert not found: {alert_id}"
            ),
            status_code=404,
        )
    return record.to_public_dict()


@router.get("/alerts/{alert_id}/evidence", summary="下载或回放预警留存音频证据（WAV）")
async def get_alert_evidence(request: Request, alert_id: str):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    record = get_monitor_service().get_alert(alert_id)
    if record is None or not record.evidence_path or not os.path.isfile(record.evidence_path):
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND",
                message=f"Evidence audio not found for alert: {alert_id}",
            ),
            status_code=404,
        )
    return FileResponse(record.evidence_path, media_type="audio/wav")


@router.post("/alerts/{alert_id}/ack", summary="预警闭环处置（确认/已处置/标记误报）")
async def acknowledge_alert(request: Request, alert_id: str, body: AlertAckRequest):
    valid, _ = validate_token(request)
    if not valid:
        return auth_error_response()
    try:
        updated = get_monitor_service().acknowledge_alert(
            alert_id,
            status=body.status,
            operator=body.operator,
            note=body.note,
        )
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    if updated is None:
        return JSONResponse(
            content=create_error_response(
                error_code="NOT_FOUND", message=f"Alert not found: {alert_id}"
            ),
            status_code=404,
        )
    return updated
