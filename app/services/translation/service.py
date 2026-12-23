"""High-level translation service with concurrency control, metrics, and batch support."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Optional

from app.core.config import settings
from app.core.metrics import get_metrics

from .base import TranslationProvider, TranslationRequest, TranslationResult
from .openai_provider import OpenAICompatTranslationProvider

logger = logging.getLogger(__name__)


class TranslationService:
    def __init__(self, provider: Optional[TranslationProvider] = None) -> None:
        self._provider: TranslationProvider = (
            provider if provider is not None else OpenAICompatTranslationProvider()
        )
        self._semaphore = asyncio.Semaphore(settings.TRANSLATION_MAX_CONCURRENCY)

    @property
    def is_configured(self) -> bool:
        return self._provider.is_configured

    @property
    def provider(self) -> TranslationProvider:
        return self._provider

    async def translate(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "auto",
        glossary: Optional[dict[str, str]] = None,
        context: str = "",
        history: Sequence[tuple[str, str]] = (),
    ) -> TranslationResult:
        req = TranslationRequest(
            text=text,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary or {},
            context=context,
            history=tuple(history),
        )
        started = time.perf_counter()
        try:
            async with self._semaphore:
                result = await self._provider.translate(req)
            get_metrics().record_translation(
                status="success",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                chars=len(text),
            )
            return result
        except Exception:
            get_metrics().record_translation(
                status="error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                chars=len(text),
            )
            raise

    async def translate_batch(
        self,
        texts: Sequence[str],
        *,
        source_lang: str = "auto",
        target_lang: str = "auto",
        glossary: Optional[dict[str, str]] = None,
        context: str = "",
    ) -> list[TranslationResult]:
        tasks = [
            self.translate(
                item,
                source_lang=source_lang,
                target_lang=target_lang,
                glossary=glossary,
                context=context,
            )
            for item in texts
        ]
        return list(await asyncio.gather(*tasks))

    async def translate_stream(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "auto",
        glossary: Optional[dict[str, str]] = None,
        context: str = "",
        history: Sequence[tuple[str, str]] = (),
    ) -> AsyncIterator[str]:
        req = TranslationRequest(
            text=text,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary or {},
            context=context,
            history=tuple(history),
        )
        started = time.perf_counter()
        ok = False
        try:
            async with self._semaphore:
                async for piece in self._provider.translate_stream(req):
                    yield piece
            ok = True
        finally:
            get_metrics().record_translation(
                status="success" if ok else "error",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                chars=len(text),
            )

    async def complete_json(
        self, *, system_prompt: str, user_prompt: str, max_tokens: int = 1024
    ) -> dict[str, Any]:
        async with self._semaphore:
            return await self._provider.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

    async def aclose(self) -> None:
        close_fn = getattr(self._provider, "aclose", None)
        if callable(close_fn):
            await close_fn()


_translation_service: Optional[TranslationService] = None


def get_translation_service() -> TranslationService:
    global _translation_service
    if _translation_service is None:
        _translation_service = TranslationService()
    return _translation_service


def reset_translation_service_for_tests(
    service: Optional[TranslationService] = None,
) -> None:
    global _translation_service
    _translation_service = service
