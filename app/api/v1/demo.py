# -*- coding: utf-8 -*-
"""Interactive Web Demo routes for Real-Time Intelligent Audio Monitoring."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.background import BackgroundTask

from app.core.exceptions import AuthenticationException
from app.core.security import validate_token
from app.utils.audio import (
    cleanup_temp_file,
    convert_audio_to_wav,
    generate_temp_audio_path,
    save_upload_file_to_temp_file,
)

router = APIRouter(tags=["Monitor Demo"])
STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


_DEMO_ASSETS: dict[str, tuple[str, str]] = {
    "app.css": ("monitor_demo.css", "text/css"),
    "audio-streamer.js": ("monitor_audio_streamer.js", "text/javascript"),
    "ui.js": ("monitor_demo_ui.js", "text/javascript"),
    "app.js": ("monitor_demo.js", "text/javascript"),
    "helpers.js": ("monitor_demo_helpers.js", "text/javascript"),
    "pipeline.js": ("monitor_demo_pipeline.js", "text/javascript"),
    "tts-voices.js": ("monitor_demo_tts_voices.js", "text/javascript"),
    "tools.js": ("monitor_demo_tools.js", "text/javascript"),
}
_NO_CACHE_HEADERS: dict[str, str] = {"Cache-Control": "no-cache, must-revalidate"}


@router.get("/monitor-demo/", include_in_schema=False)
async def monitor_demo_slash_redirect():
    return RedirectResponse(url="../monitor-demo", status_code=307)


@router.get("/monitor-demo", include_in_schema=False)
async def monitor_demo_page():
    return FileResponse(
        STATIC_DIR / "monitor_demo.html",
        media_type="text/html",
        headers=_NO_CACHE_HEADERS,
    )


@router.get("/monitor-demo/{asset_name}", include_in_schema=False)
async def monitor_demo_asset(asset_name: str):
    spec = _DEMO_ASSETS.get(asset_name)
    if spec is None:
        return JSONResponse({"detail": "Demo asset not found"}, status_code=404)
    filename, media_type = spec
    return FileResponse(
        STATIC_DIR / filename, media_type=media_type, headers=_NO_CACHE_HEADERS
    )


@router.post("/monitor-demo/transcode-wav", include_in_schema=False)
async def monitor_demo_transcode_wav(
    request: Request, file: UploadFile = File(...)
):
    """Server-side FFmpeg fallback for audio codecs browsers cannot demux natively."""
    valid, msg = validate_token(request)
    if not valid:
        raise AuthenticationException(msg, "monitor_demo_transcode")

    in_path: Optional[str] = None
    out_path: Optional[str] = None
    try:
        in_path, _ = await save_upload_file_to_temp_file(file)
        out_path = generate_temp_audio_path(prefix="demo_preview", suffix=".wav")
        await asyncio.to_thread(convert_audio_to_wav, in_path, out_path, 16000)
        return FileResponse(
            out_path,
            media_type="audio/wav",
            filename="preview_16k.wav",
            background=BackgroundTask(cleanup_temp_file, out_path),
        )
    except BaseException:
        if out_path:
            cleanup_temp_file(out_path)
        raise
    finally:
        if in_path:
            cleanup_temp_file(in_path)
