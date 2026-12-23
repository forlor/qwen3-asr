# -*- coding: utf-8 -*-
"""翻译模块 API（中译英 / 英译中，独立调用 + 批量 + SSE 流式）"""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Literal, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.security import validate_token
from app.services.translation import get_translation_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Translation"])


class TranslateRequestBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=32000, description="待翻译文本")
    source_lang: Literal["auto", "zh", "en"] = Field(
        default="auto", description="源语言：auto / zh / en"
    )
    target_lang: Literal["auto", "zh", "en"] = Field(
        default="auto", description="目标语言：auto / zh / en"
    )
    glossary: dict[str, str] = Field(
        default_factory=dict, description="术语表映射，如 {'光谷水投': 'Optics Valley Water'}"
    )
    context: str = Field(default="", max_length=2048, description="领域上下文提示")
    stream: bool = Field(default=False, description="是否以 SSE 流式返回译文")


class TranslateBatchRequestBody(BaseModel):
    texts: list[str] = Field(
        ..., min_length=1, max_length=200, description="待批量翻译文本列表"
    )
    source_lang: Literal["auto", "zh", "en"] = "auto"
    target_lang: Literal["auto", "zh", "en"] = "auto"
    glossary: dict[str, str] = Field(default_factory=dict)
    context: str = Field(default="", max_length=2048)


def _auth_error() -> JSONResponse:
    return JSONResponse(
        content=create_error_response(
            error_code="AUTHENTICATION_FAILED",
            message="Invalid authentication",
        ),
        status_code=401,
    )


@router.post(
    "/translate",
    summary="中译英 / 英译中文本翻译",
    description="调用配置的 OpenAI 兼容大模型（如 Qwen4-25B-A3B）进行中英互译，支持 auto 自动识别方向、术语表、上下文与 SSE 流式输出。",
)
async def translate_text(request: Request, body: TranslateRequestBody):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    service = get_translation_service()
    if not service.is_configured:
        return JSONResponse(
            content=create_error_response(
                error_code="SERVICE_UNAVAILABLE",
                message="Translation backend not configured (set TRANSLATION_API_BASE)",
            ),
            status_code=503,
        )

    if body.stream:
        async def sse_gen() -> AsyncIterator[bytes]:
            try:
                async for piece in service.translate_stream(
                    body.text,
                    source_lang=body.source_lang,
                    target_lang=body.target_lang,
                    glossary=body.glossary,
                    context=body.context,
                ):
                    payload = json.dumps({"delta": piece}, ensure_ascii=False)
                    yield f"data: {payload}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            except Exception as exc:
                logger.exception("Streaming translation failed")
                err = json.dumps({"error": str(exc)}, ensure_ascii=False)
                yield f"data: {err}\n\n".encode("utf-8")

        return StreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result = await service.translate(
            body.text,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            glossary=body.glossary,
            context=body.context,
        )
        return {
            "source_text": result.source_text,
            "translated_text": result.translated_text,
            "source_lang": result.source_lang,
            "target_lang": result.target_lang,
            "model": result.model,
            "latency_ms": result.latency_ms,
        }
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Translation request failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.post(
    "/translate/batch",
    summary="批量分段中英互译",
    description="并发翻译多条文本（适合离线 ASR segments 批量生成双语字幕），保持输入顺序返回。",
)
async def translate_batch(request: Request, body: TranslateBatchRequestBody):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    service = get_translation_service()
    if not service.is_configured:
        return JSONResponse(
            content=create_error_response(
                error_code="SERVICE_UNAVAILABLE",
                message="Translation backend not configured (set TRANSLATION_API_BASE)",
            ),
            status_code=503,
        )

    try:
        results = await service.translate_batch(
            body.texts,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            glossary=body.glossary,
            context=body.context,
        )
        return {
            "items": [
                {
                    "index": idx,
                    "source_text": item.source_text,
                    "translated_text": item.translated_text,
                    "source_lang": item.source_lang,
                    "target_lang": item.target_lang,
                    "latency_ms": item.latency_ms,
                }
                for idx, item in enumerate(results)
            ],
            "model": results[0].model if results else "",
        }
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("Batch translation request failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )
