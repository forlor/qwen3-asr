"""High-level Jev audio evaluation orchestration and metrics."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from app.core.exceptions import InvalidParameterException
from app.core.metrics import get_metrics

from .client import JevClient
from .presets import JevTaskSpec, get_preset_tasks

logger = logging.getLogger(__name__)


class JevService:
    def __init__(self, client: Optional[JevClient] = None) -> None:
        self._client = client if client is not None else JevClient()

    @property
    def is_configured(self) -> bool:
        return self._client.is_configured

    async def health(self) -> dict[str, Any]:
        return await self._client.health()

    async def aclose(self) -> None:
        close_fn = getattr(self._client, "aclose", None)
        if callable(close_fn):
            await close_fn()

    def _resolve_tasks(
        self,
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> list[JevTaskSpec]:
        resolved: list[JevTaskSpec] = []
        seen: set[str] = set()
        if presets:
            try:
                for spec in get_preset_tasks(presets):
                    if spec.id not in seen:
                        resolved.append(spec)
                        seen.add(spec.id)
            except ValueError as exc:
                raise InvalidParameterException(str(exc)) from exc
        for spec in tasks or []:
            if spec.id not in seen:
                resolved.append(spec)
                seen.add(spec.id)
        if not resolved:
            raise InvalidParameterException(
                "At least one Jev preset or custom task must be specified"
            )
        return resolved

    async def decide_file(
        self,
        *,
        audio_path: str,
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        resolved = self._resolve_tasks(tasks=tasks, presets=presets)
        started = time.perf_counter()
        metrics = get_metrics()
        try:
            resp = await self._client.decide_file(
                audio_path=audio_path, tasks=resolved
            )
            metrics.record_jev(
                status="success",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            return resp
        except Exception:
            metrics.record_jev(
                status="error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise

    async def decide_pcm(
        self,
        *,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if not pcm_bytes:
            raise InvalidParameterException("Empty PCM audio payload for Jev decision")
        resolved = self._resolve_tasks(tasks=tasks, presets=presets)
        started = time.perf_counter()
        metrics = get_metrics()
        try:
            resp = await self._client.decide_pcm(
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                tasks=resolved,
            )
            metrics.record_jev(
                status="success",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            return resp
        except Exception:
            metrics.record_jev(
                status="error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise

    async def decide_windows(
        self,
        *,
        audio_path: str,
        windows: list[dict[str, Any]],
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if not windows:
            return {"model": "", "elapsed_ms": 0.0, "windows": []}
        resolved = self._resolve_tasks(tasks=tasks, presets=presets)
        started = time.perf_counter()
        metrics = get_metrics()
        try:
            resp = await self._client.decide_windows(
                audio_path=audio_path, windows=windows, tasks=resolved
            )
            metrics.record_jev(
                status="success",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            return resp
        except Exception:
            metrics.record_jev(
                status="error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise


_jev_service: Optional[JevService] = None


def get_jev_service() -> JevService:
    global _jev_service
    if _jev_service is None:
        _jev_service = JevService()
    return _jev_service


def reset_jev_service_for_tests(service: Optional[JevService] = None) -> None:
    global _jev_service
    _jev_service = service
