"""Private Qwen-Audio-3.1-Jev inference server (runs in /opt/venv-jev on 127.0.0.1:8004).

Exposes internal endpoints:
- GET  /health
- GET  /v1/config
- POST /v1/decide  (supports audio_path, audio_pcm_base64, and batched windows=[...])
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import logging
import os
import tempfile
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .engine import JevEngine, _build_official_request, _normalize_jev_output
from .presets import JevTaskSpec, get_preset_tasks

logger = logging.getLogger("jev-server")

__all__ = ["DecideRequest", "JevEngine", "WindowSpec", "_build_official_request", "_normalize_jev_output", "create_app"]


class WindowSpec(BaseModel):
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    reason: str = Field(default="", max_length=64)


class DecideRequest(BaseModel):
    audio_path: Optional[str] = Field(default=None)
    audio_pcm_base64: Optional[str] = Field(default=None)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    tasks: list[JevTaskSpec] = Field(default_factory=list)
    presets: list[str] = Field(default_factory=list)
    windows: list[WindowSpec] = Field(default_factory=list)


def _pcm16_to_temp_wav(pcm_bytes: bytes, sample_rate: int) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        path = tmp.name
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return path


def _resolve_request_tasks(body: DecideRequest) -> list[JevTaskSpec]:
    resolved: list[JevTaskSpec] = []
    seen_ids: set[str] = set()
    if body.presets:
        for task in get_preset_tasks(body.presets):
            if task.id not in seen_ids:
                resolved.append(task)
                seen_ids.add(task.id)
    for task in body.tasks:
        if task.id not in seen_ids:
            resolved.append(task)
            seen_ids.add(task.id)
    if not resolved:
        raise ValueError("At least one task or preset must be provided")
    return resolved


def _run_engine_decide(
    engine: Any,
    *,
    audio_path: str,
    pcm_bytes: Optional[bytes],
    sample_rate: int,
    tasks: list[JevTaskSpec],
    windows: list[dict[str, Any]],
) -> dict[str, Any]:
    if windows:
        if not audio_path or not os.path.isfile(audio_path):
            raise ValueError("windows batching requires a valid local audio_path")
        if hasattr(engine, "decide_windows"):
            return {"windows": engine.decide_windows(audio_path, windows, tasks)}
        return {
            "windows": [
                {
                    "start_sec": w["start_sec"],
                    "end_sec": w["end_sec"],
                    "reason": w.get("reason", ""),
                    "results": engine.decide(audio_path, tasks),
                }
                for w in windows
            ]
        }

    if pcm_bytes is not None:
        if hasattr(engine, "decide_pcm"):
            return {"results": engine.decide_pcm(pcm_bytes, sample_rate, tasks)}
        temp_wav = _pcm16_to_temp_wav(pcm_bytes, sample_rate)
        try:
            return {"results": engine.decide(temp_wav, tasks)}
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

    return {"results": engine.decide(audio_path, tasks)}


def create_app(engine_factory=None) -> FastAPI:
    model_dir = os.getenv(
        "JEV_MODEL_PATH",
        str(Path(__file__).resolve().parents[3] / "models/jev/Qwen-Audio-3.1-Jev-Tiny"),
    )
    variant = os.getenv("JEV_MODEL_VARIANT", "qwen-audio-3.1-jev-tiny").strip()
    token = os.getenv("JEV_INTERNAL_TOKEN", "").strip()
    max_concurrent = max(1, int(os.getenv("JEV_MAX_CONCURRENT_REQUESTS", "4")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = (
            engine_factory(model_dir, variant)
            if engine_factory is not None
            else JevEngine(model_dir, variant=variant)
        )
        app.state.engine = engine
        app.state.semaphore = asyncio.Semaphore(max_concurrent)
        await asyncio.to_thread(engine.load)
        app.state.ready = bool(engine.ready)
        try:
            yield
        finally:
            app.state.ready = False
            engine.shutdown()

    app = FastAPI(title="Qwen-Audio-3.1-Jev inference", lifespan=lifespan)
    app.state.ready = False

    def authorized(headers) -> bool:
        return not token or hmac.compare_digest(
            headers.get("authorization", ""), f"Bearer {token}"
        )

    @app.get("/health")
    async def health():
        ready = bool(app.state.ready)
        return JSONResponse(
            {"ready": ready, "model": "Qwen-Audio-3.1-Jev-Tiny", "variant": variant},
            status_code=200 if ready else 503,
        )

    @app.get("/v1/config")
    async def config(request: Request):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return {
            "ready": bool(app.state.ready),
            "model": "Qwen-Audio-3.1-Jev-Tiny",
            "variant": variant,
            "supported_tasks": ["noul", "choice", "score"],
            "supports_windows_batch": True,
        }

    @app.post("/v1/decide")
    async def decide(request: Request, body: DecideRequest):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if not app.state.ready:
            return JSONResponse({"error": "Jev engine not ready"}, status_code=503)

        try:
            resolved_tasks = _resolve_request_tasks(body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        target_audio_path = (body.audio_path or "").strip()
        pcm_bytes: Optional[bytes] = None
        if target_audio_path:
            if not os.path.isfile(target_audio_path):
                return JSONResponse(
                    {"error": f"audio_path does not exist: {target_audio_path}"},
                    status_code=400,
                )
        elif body.audio_pcm_base64:
            try:
                pcm_bytes = base64.b64decode(body.audio_pcm_base64)
            except Exception as exc:
                return JSONResponse(
                    {"error": f"Invalid audio_pcm_base64: {exc}"}, status_code=400
                )
            if not pcm_bytes:
                return JSONResponse(
                    {"error": "Decoded audio_pcm_base64 is empty"}, status_code=400
                )
        else:
            return JSONResponse(
                {"error": "Either audio_path or audio_pcm_base64 is required"},
                status_code=400,
            )

        windows_list = [w.model_dump() for w in body.windows]
        started = time.perf_counter()
        try:
            async with app.state.semaphore:
                payload = await asyncio.to_thread(
                    _run_engine_decide,
                    app.state.engine,
                    audio_path=target_audio_path,
                    pcm_bytes=pcm_bytes,
                    sample_rate=body.sample_rate,
                    tasks=resolved_tasks,
                    windows=windows_list,
                )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {"model": variant, "elapsed_ms": elapsed_ms, **payload}
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            logger.exception("Jev decide failed: %s", exc)
            return JSONResponse({"error": str(exc)}, status_code=500)

    return app
