# -*- coding: utf-8 -*-
"""TTS API routes (OpenAI-compatible /v1/audio/speech, /v1/tts/clone, WS /v1/tts/stream)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Optional

from fastapi import (
    APIRouter,
    File,
    Form,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.core.exceptions import (
    APIException,
    create_error_response,
    get_http_status_code,
)
from app.core.executor import run_sync
from app.core.security import validate_token, validate_websocket_token
from app.services.tts import get_tts_service, wav_streaming_header
from app.services.voices import get_voice_service
from app.utils.audio import (
    cleanup_temp_file,
    normalize_audio_for_asr,
    save_upload_file_to_temp_file,
)

from .common import (
    auth_error_response as _auth_error,
    prepare_prompt_wav_24k,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["TTS"])


class SpeechRequest(BaseModel):
    model: str = Field(default="fun-cosyvoice3", description="TTS 模型名称")
    input: str = Field(..., min_length=1, max_length=10000, description="待合成文本")
    voice: Optional[str] = Field(
        default=None,
        description="音色库 voice_id（省略时使用服务端 TTS_DEFAULT_VOICE）",
    )
    instruct: str = Field(
        default="",
        max_length=500,
        description=(
            "可选自然语言控制提示词（留空走 zero-shot 原汁原味复刻参考音频语气/方言/语速；"
            "仅在需显式切换方言或强情感时填写，如 '用四川话说' 或 '语气严厉严肃'）"
        ),
    )
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="语速倍率 (0.5-2.0)")
    auto_prosody: bool = Field(
        default=False,
        description="是否结合文本语义自动插入 [breath]/[sigh]/<strong> 等微动作标签（保持 zero-shot 原声语气，不覆盖音色）",
    )
    response_format: str = Field(
        default="wav", description="输出音频格式: wav | mp3 | pcm"
    )
    stream: bool = Field(
        default=False, description="是否流式返回音频分片（支持 pcm / wav）"
    )


def _stream_audio_response(
    *,
    sample_rate: int,
    pcm_iter: AsyncIterator[bytes],
    response_format: str,
    cleanup_paths: list[str] | None = None,
) -> StreamingResponse:
    fmt = (response_format or "wav").strip().lower()
    media_type = "audio/pcm" if fmt == "pcm" else "audio/wav"

    async def _body() -> AsyncIterator[bytes]:
        try:
            if fmt == "wav":
                yield wav_streaming_header(sample_rate)
            async for chunk in pcm_iter:
                yield chunk
        finally:
            if cleanup_paths:
                for path in cleanup_paths:
                    cleanup_temp_file(path)

    return StreamingResponse(
        _body(),
        media_type=media_type,
        headers={
            "X-Audio-Sample-Rate": str(sample_rate),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _auto_transcribe_prompt(wav_path: str) -> str:
    """Use the local R2T2 ASR engine to transcribe a prompt reference clip."""
    import librosa
    from app.services.asr.punctuation import restore_punctuation
    from app.services.realtime.client import transcribe_segment

    def _run() -> str:
        audio, _ = librosa.load(wav_path, sr=16000, mono=True)
        raw = transcribe_segment(audio, "")
        texts = restore_punctuation([raw]) if raw else [""]
        return (texts[0] if texts else raw).strip()

    return await run_sync(_run)


@router.post(
    "/audio/speech",
    summary="语音合成（OpenAI 兼容 + 音色克隆 + 自然语调提示词）",
    description="使用 Fun-CosyVoice3-0.5B-2512 合成自然语音；支持通过 voice 指定音色库 ID，通过 instruct 控制情感/语调/方言/语速。",
)
async def create_speech(request: Request, body: SpeechRequest):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    fmt = (body.response_format or "wav").strip().lower()
    if fmt not in {"wav", "mp3", "pcm"}:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message=f"Unsupported response_format: {body.response_format} (expected wav, mp3, or pcm)",
            ),
            status_code=400,
        )
    if body.stream and fmt == "mp3":
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="Streaming TTS supports response_format='pcm' or 'wav' only",
            ),
            status_code=400,
        )

    try:
        voice_service = get_voice_service()
        resolved_id, prompt_wav_path, prompt_text = voice_service.resolve_voice(
            body.voice
        )
        tts_service = get_tts_service()

        if body.stream:
            sample_rate, pcm_iter = await tts_service.stream_pcm(
                text=body.input,
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
                instruct=body.instruct,
                speed=body.speed,
                auto_prosody=body.auto_prosody,
            )
            resp = _stream_audio_response(
                sample_rate=sample_rate,
                pcm_iter=pcm_iter,
                response_format=fmt,
            )
            resp.headers["X-Voice-ID"] = resolved_id
            return resp

        audio_bytes, media_type, sample_rate = await tts_service.synthesize_bytes(
            text=body.input,
            prompt_wav_path=prompt_wav_path,
            prompt_text=prompt_text,
            instruct=body.instruct,
            speed=body.speed,
            response_format=fmt,
            auto_prosody=body.auto_prosody,
        )
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={
                "X-Audio-Sample-Rate": str(sample_rate),
                "X-Voice-ID": resolved_id,
            },
        )
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("TTS /v1/audio/speech failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )


@router.post(
    "/tts/clone",
    summary="即时零样本音色克隆合成",
    description="直接上传 3~10 秒单人参考音频进行零样本克隆合成，可叠加 instruct 自然语调提示词；未提供 prompt_text 且未填 instruct 时自动调用 R2T2 转写参考音频。",
)
async def clone_speech(
    request: Request,
    text: str = Form(..., min_length=1, max_length=10000),
    prompt_audio: UploadFile = File(...),
    prompt_text: Optional[str] = Form(default=None),
    instruct: str = Form(default=""),
    speed: float = Form(default=1.0, ge=0.5, le=2.0),
    auto_prosody: bool = Form(default=False),
    response_format: str = Form(default="wav"),
    stream: bool = Form(default=False),
):
    valid, _ = validate_token(request)
    if not valid:
        return _auth_error()

    fmt = (response_format or "wav").strip().lower()
    if fmt not in {"wav", "mp3", "pcm"}:
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message=f"Unsupported response_format: {response_format}",
            ),
            status_code=400,
        )
    if stream and fmt == "mp3":
        return JSONResponse(
            content=create_error_response(
                error_code="INVALID_PARAMETER",
                message="Streaming TTS supports response_format='pcm' or 'wav' only",
            ),
            status_code=400,
        )

    cleanup_paths: list[str] = []
    transferred_cleanup = False
    try:
        raw_path, _ = await save_upload_file_to_temp_file(prompt_audio)
        cleanup_paths.append(raw_path)

        try:
            prompt_wav_path = await run_sync(prepare_prompt_wav_24k, raw_path)
            cleanup_paths.append(prompt_wav_path)
        except Exception:
            normalized = await run_sync(normalize_audio_for_asr, raw_path, 16000)
            if normalized.path != raw_path:
                cleanup_paths.append(normalized.path)
            prompt_wav_path = normalized.path

        resolved_prompt_text = (prompt_text or "").strip()
        if not instruct.strip() and not resolved_prompt_text:
            resolved_prompt_text = await _auto_transcribe_prompt(prompt_wav_path)

        tts_service = get_tts_service()
        if stream:
            sample_rate, pcm_iter = await tts_service.stream_pcm(
                text=text,
                prompt_wav_path=prompt_wav_path,
                prompt_text=resolved_prompt_text,
                instruct=instruct,
                speed=speed,
                auto_prosody=auto_prosody,
            )
            transferred_cleanup = True
            return _stream_audio_response(
                sample_rate=sample_rate,
                pcm_iter=pcm_iter,
                response_format=fmt,
                cleanup_paths=cleanup_paths,
            )

        audio_bytes, media_type, sample_rate = await tts_service.synthesize_bytes(
            text=text,
            prompt_wav_path=prompt_wav_path,
            prompt_text=resolved_prompt_text,
            instruct=instruct,
            speed=speed,
            response_format=fmt,
            auto_prosody=auto_prosody,
        )
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"X-Audio-Sample-Rate": str(sample_rate)},
        )
    except APIException as exc:
        return JSONResponse(
            content=exc.to_dict(), status_code=get_http_status_code(exc.status_code)
        )
    except Exception as exc:
        logger.exception("TTS /v1/tts/clone failed")
        return JSONResponse(
            content=create_error_response(
                error_code="DEFAULT_SERVER_ERROR", message=str(exc)
            ),
            status_code=500,
        )
    finally:
        if not transferred_cleanup:
            for path in cleanup_paths:
                cleanup_temp_file(path)


@router.websocket("/tts/stream")
async def tts_stream_ws(websocket: WebSocket):
    """WebSocket streaming TTS: send JSON text messages, receive binary PCM16 audio frames."""
    valid, reason = validate_websocket_token(websocket)
    if not valid:
        await websocket.close(code=4401, reason=reason[:120])
        return

    await websocket.accept()
    try:
        raw_init = await asyncio.wait_for(websocket.receive_text(), timeout=15.0)
        init_payload = json.loads(raw_init) if raw_init.strip() else {}
        if not isinstance(init_payload, dict):
            await websocket.send_json(
                {"type": "error", "message": "Handshake must be a JSON object"}
            )
            await websocket.close(code=1008)
            return

        voice_id = init_payload.get("voice")
        default_instruct = str(init_payload.get("instruct") or "")
        default_speed = float(init_payload.get("speed") or 1.0)
        default_auto_prosody = bool(init_payload.get("auto_prosody", False))

        resolved_id, prompt_wav_path, prompt_text = get_voice_service().resolve_voice(
            voice_id
        )
        await websocket.send_json(
            {"type": "ready", "voice": resolved_id, "sample_rate": 24000}
        )

        tts_service = get_tts_service()
        while True:
            raw_msg = await websocket.receive_text()
            if raw_msg.strip().lower() == "end":
                await websocket.send_json({"type": "done"})
                break
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                msg = {"text": raw_msg}

            if isinstance(msg, dict) and msg.get("type") == "end":
                await websocket.send_json({"type": "done"})
                break

            text = str(msg.get("text") or "").strip() if isinstance(msg, dict) else ""
            if not text:
                continue

            instruct = (
                str(msg["instruct"])
                if isinstance(msg, dict) and "instruct" in msg
                else default_instruct
            )
            speed = (
                float(msg["speed"])
                if isinstance(msg, dict) and "speed" in msg
                else default_speed
            )
            auto_prosody = (
                bool(msg["auto_prosody"])
                if isinstance(msg, dict) and "auto_prosody" in msg
                else default_auto_prosody
            )
            sample_rate, pcm_iter = await tts_service.stream_pcm(
                text=text,
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
                instruct=instruct,
                speed=speed,
                auto_prosody=auto_prosody,
            )
            async for chunk in pcm_iter:
                await websocket.send_bytes(chunk)
            await websocket.send_json(
                {"type": "segment_done", "sample_rate": sample_rate}
            )
    except WebSocketDisconnect:
        pass
    except APIException as exc:
        try:
            await websocket.send_json(
                {"type": "error", "error_code": exc.error_code, "message": exc.message}
            )
            await websocket.close(code=1008)
        except Exception:
            pass
    except Exception as exc:
        logger.exception("TTS WebSocket failed")
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass
