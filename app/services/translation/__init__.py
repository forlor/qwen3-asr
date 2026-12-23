"""Pluggable translation module (zh <-> en) backed by OpenAI-compatible LLM."""

from .base import TranslationProvider, TranslationRequest, TranslationResult
from .openai_provider import (
    OpenAICompatTranslationProvider,
    detect_zh_en,
    resolve_language_pair,
)
from .realtime_bridge import RealtimeTranslationBridge
from .service import (
    TranslationService,
    get_translation_service,
    reset_translation_service_for_tests,
)

__all__ = [
    "OpenAICompatTranslationProvider",
    "RealtimeTranslationBridge",
    "TranslationProvider",
    "TranslationRequest",
    "TranslationResult",
    "TranslationService",
    "detect_zh_en",
    "get_translation_service",
    "reset_translation_service_for_tests",
    "resolve_language_pair",
]
