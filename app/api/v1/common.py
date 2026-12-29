# -*- coding: utf-8 -*-
"""Shared validation, auth, and audio helper functions for v1 API routers."""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Optional

from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.exceptions import create_error_response
from app.services.realtime.protocol import MAX_CONTEXT_CHARACTERS, filter_extra_hotwords


def auth_error_response() -> JSONResponse:
    return JSONResponse(
        content=create_error_response(
            error_code="AUTHENTICATION_FAILED",
            message="Invalid authentication",
        ),
        status_code=401,
    )


def invalid_param_response(message: str) -> JSONResponse:
    return JSONResponse(
        content=create_error_response(
            error_code="INVALID_PARAMETER",
            message=message,
        ),
        status_code=400,
    )


def build_asr_context(
    language: Optional[str],
    prompt: Optional[str],
    hotwords: Optional[str],
    *,
    scene: Optional[str] = None,
) -> tuple[str, Optional[JSONResponse]]:
    """Build combined ASR context string, validate user budget, and append non-duplicate defaults."""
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
        return "", invalid_param_response(
            f"Combined prompt and hotwords exceed {MAX_CONTEXT_CHARACTERS} characters"
        )
    extra_sources = []
    if scene and not (hotwords and hotwords.strip()):
        from app.services.monitor.scenes import get_scene_profile

        extra_sources.append(get_scene_profile(scene).asr_hotwords)
    extra_sources.append((settings.ASR_DEFAULT_HOTWORDS or "").strip())
    for src in extra_sources:
        extra = filter_extra_hotwords(src, context)
        if extra:
            sep = "\n" if context else ""
            budget = MAX_CONTEXT_CHARACTERS - len(context) - len(sep)
            if budget > 0:
                context = f"{context}{sep}{extra[:budget]}"
    return context, None


def validate_webhook_url(webhook_url: Optional[str]) -> Optional[JSONResponse]:
    if webhook_url and not webhook_url.startswith(("http://", "https://")):
        return invalid_param_response("webhook_url must start with http:// or https://")
    return None


def parse_json_dict(raw: Optional[str], *, field_name: str = "metadata") -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    return parsed


def prepare_prompt_wav_24k(src_path: str) -> str:
    """Decode and purify any uploaded prompt audio into a 24kHz mono PCM16 WAV."""
    from app.services.voices.audio_clean import write_clean_prompt_wav_24k

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".wav", dir=os.path.dirname(src_path) or None
    ) as tmp:
        out_path = tmp.name
    try:
        write_clean_prompt_wav_24k(src_path, out_path, denoise=True)
        return out_path
    except Exception:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise
