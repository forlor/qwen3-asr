"""Pluggable translation provider interface and shared data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class TranslationRequest:
    text: str
    source_lang: str = "auto"  # auto | zh | en
    target_lang: str = "auto"  # auto | zh | en
    glossary: dict[str, str] = field(default_factory=dict)
    context: str = ""
    history: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TranslationResult:
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    model: str
    latency_ms: float


class TranslationProvider(ABC):
    """Abstract translation backend (external OpenAI-compat LLM or local MT service)."""

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        ...

    @abstractmethod
    async def translate(self, request: TranslationRequest) -> TranslationResult:
        ...

    @abstractmethod
    async def translate_stream(
        self, request: TranslationRequest
    ) -> AsyncIterator[str]:
        ...

    @abstractmethod
    async def complete_json(
        self, *, system_prompt: str, user_prompt: str, max_tokens: int = 1024
    ) -> dict[str, object]:
        """Structured JSON completion helper (used by dialogue role identification)."""
        ...
