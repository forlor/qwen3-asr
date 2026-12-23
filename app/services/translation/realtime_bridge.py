"""Realtime ASR-to-Translation debounced bridge for /v1/stream."""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Optional

from .service import TranslationService, get_translation_service

logger = logging.getLogger(__name__)


def _direction_to_pair(
    direction: str, detected_lang: Optional[str]
) -> tuple[str, str]:
    d = (direction or "auto").strip().lower()
    if d == "zh2en":
        return "zh", "en"
    if d == "en2zh":
        return "en", "zh"
    if detected_lang in {"zh", "en"}:
        return detected_lang, ("en" if detected_lang == "zh" else "zh")
    return "auto", "auto"


class RealtimeTranslationBridge:
    """Consumes stable R2T2 prefixes and Silero utterance_end events to emit live translations."""

    def __init__(
        self,
        *,
        direction: str = "auto",
        glossary: Optional[dict[str, str]] = None,
        context: str = "",
        min_delta_chars: int = 6,
        min_interval_sec: float = 0.5,
        service: Optional[TranslationService] = None,
    ) -> None:
        self.direction = direction
        self.glossary = glossary or {}
        self.context = context
        self.min_delta_chars = max(1, int(min_delta_chars))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._service = service or get_translation_service()

        self._current_utterance: int = 0
        self._buffer: str = ""
        self._last_translated_len: int = 0
        self._last_call_time: float = 0.0
        self._history: deque[tuple[str, str]] = deque(maxlen=3)

    async def on_asr_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Process one R2T2 stream event and return 0 or 1 translation event."""
        utterance = int(event.get("utterance", self._current_utterance))
        if utterance != self._current_utterance:
            self._current_utterance = utterance
            self._buffer = ""
            self._last_translated_len = 0

        delta = str(event.get("delta") or "")
        if delta:
            self._buffer += delta

        utterance_end = bool(event.get("utterance_end")) or bool(event.get("done"))
        text = self._buffer.strip()
        if not text:
            if utterance_end:
                self._buffer = ""
                self._last_translated_len = 0
            return []

        now = time.monotonic()
        new_chars = len(text) - self._last_translated_len
        should_emit_partial = (
            not utterance_end
            and new_chars >= self.min_delta_chars
            and (now - self._last_call_time) >= self.min_interval_sec
        )
        if not utterance_end and not should_emit_partial:
            return []

        src_lang, tgt_lang = _direction_to_pair(self.direction, event.get("language"))
        try:
            result = await self._service.translate(
                text,
                source_lang=src_lang,
                target_lang=tgt_lang,
                glossary=self.glossary,
                context=self.context,
                history=list(self._history),
            )
        except Exception as exc:
            logger.warning(
                "Realtime translation failed for utterance %d: %s", utterance, exc
            )
            if utterance_end:
                self._buffer = ""
                self._last_translated_len = 0
            return []

        self._last_translated_len = len(text)
        self._last_call_time = time.monotonic()

        out_event: dict[str, Any] = {
            "type": "translation_final" if utterance_end else "translation_delta",
            "utterance": utterance,
            "source_text": text,
            "translated_text": result.translated_text,
            "source_lang": result.source_lang,
            "target_lang": result.target_lang,
            "final": utterance_end,
        }
        if utterance_end:
            self._history.append((text, result.translated_text))
            self._buffer = ""
            self._last_translated_len = 0
        return [out_event]
