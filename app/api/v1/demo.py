# -*- coding: utf-8 -*-
"""Interactive Web Demo routes for Real-Time Intelligent Audio Monitoring."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, RedirectResponse

router = APIRouter(tags=["Monitor Demo"])
STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


@router.get("/monitor-demo/", include_in_schema=False)
async def monitor_demo_slash_redirect():
    return RedirectResponse(url="../monitor-demo", status_code=307)


@router.get("/monitor-demo", include_in_schema=False)
async def monitor_demo_page():
    return FileResponse(STATIC_DIR / "monitor_demo.html", media_type="text/html")


@router.get("/monitor-demo/app.css", include_in_schema=False)
async def monitor_demo_css():
    return FileResponse(STATIC_DIR / "monitor_demo.css", media_type="text/css")


@router.get("/monitor-demo/audio-streamer.js", include_in_schema=False)
async def monitor_demo_audio_streamer():
    return FileResponse(
        STATIC_DIR / "monitor_audio_streamer.js", media_type="text/javascript"
    )


@router.get("/monitor-demo/ui.js", include_in_schema=False)
async def monitor_demo_ui_js():
    return FileResponse(STATIC_DIR / "monitor_demo_ui.js", media_type="text/javascript")


@router.get("/monitor-demo/app.js", include_in_schema=False)
async def monitor_demo_js():
    return FileResponse(STATIC_DIR / "monitor_demo.js", media_type="text/javascript")
