"""OpenAI-compatible /v1/chat/completions translation provider (e.g. Qwen4-25B-A3B)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException, InvalidParameterException

from .base import TranslationProvider, TranslationRequest, TranslationResult

logger = logging.getLogger(__name__)

_LANG_NAMES = {
    "zh": "Chinese (Simplified)",
    "en": "English",
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def detect_zh_en(text: str) -> str:
    """Detect primary language between Chinese ('zh') and English ('en')."""
    zh_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_letters = len(re.findall(r"[A-Za-z]", text))
    if zh_chars == 0 and en_letters == 0:
        return "zh"
    # Chinese characters carry higher semantic density than single Latin letters.
    return "zh" if zh_chars * 2 >= en_letters else "en"


def resolve_language_pair(
    text: str, source_lang: str = "auto", target_lang: str = "auto"
) -> tuple[str, str]:
    src = (source_lang or "auto").strip().lower()
    tgt = (target_lang or "auto").strip().lower()
    if src not in {"auto", "zh", "en"}:
        raise InvalidParameterException(f"Unsupported source_lang: {source_lang}")
    if tgt not in {"auto", "zh", "en"}:
        raise InvalidParameterException(f"Unsupported target_lang: {target_lang}")
    if src == "auto":
        src = detect_zh_en(text)
    if tgt == "auto":
        tgt = "en" if src == "zh" else "zh"
    return src, tgt


def build_translation_messages(
    request: TranslationRequest, *, source_lang: str, target_lang: str
) -> list[dict[str, str]]:
    src_name = _LANG_NAMES.get(source_lang, source_lang)
    tgt_name = _LANG_NAMES.get(target_lang, target_lang)

    sys_lines = [
        f"You are a professional simultaneous translator specializing in {src_name} to {tgt_name} translation.",
        f"Translate the user's text faithfully and naturally into {tgt_name}.",
        "Rules:",
        "1. Output ONLY the translated text. Never add explanations, notes, quotes, or prefixes.",
        "2. Preserve numbers, proper nouns, codes, and formatting accurately.",
        "3. Smooth out minor spoken disfluencies (e.g., '呃', '那个', 'uh', 'um') while keeping exact meaning.",
    ]
    if request.glossary:
        terms = "\n".join(f"- {k} => {v}" for k, v in request.glossary.items())
        sys_lines.append(f"Mandatory terminology glossary:\n{terms}")
    if request.context:
        sys_lines.append(f"Domain context:\n{request.context.strip()}")

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n".join(sys_lines)}
    ]
    for prev_src, prev_tgt in request.history[-3:]:
        if prev_src.strip() and prev_tgt.strip():
            messages.append({"role": "user", "content": prev_src.strip()})
            messages.append({"role": "assistant", "content": prev_tgt.strip()})

    messages.append({"role": "user", "content": request.text})
    return messages


def _strip_thinking(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned


class OpenAICompatTranslationProvider(TranslationProvider):
    """Async OpenAI-compatible /v1/chat/completions client (zero local GPU VRAM)."""

    def __init__(
        self,
        *,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        disable_thinking: Optional[bool] = None,
    ) -> None:
        self._api_base = api_base
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._disable_thinking = disable_thinking

    @property
    def api_base(self) -> str:
        base = (
            self._api_base
            if self._api_base is not None
            else settings.TRANSLATION_API_BASE
        )
        return base.strip().rstrip("/")

    @property
    def api_key(self) -> str:
        return (
            self._api_key
            if self._api_key is not None
            else settings.TRANSLATION_API_KEY
        )

    @property
    def model(self) -> str:
        return self._model if self._model is not None else settings.TRANSLATION_MODEL

    @property
    def timeout(self) -> float:
        return (
            self._timeout
            if self._timeout is not None
            else settings.TRANSLATION_TIMEOUT_SECONDS
        )

    @property
    def disable_thinking(self) -> bool:
        return (
            self._disable_thinking
            if self._disable_thinking is not None
            else settings.TRANSLATION_DISABLE_THINKING
        )

    @property
    def is_configured(self) -> bool:
        return bool(settings.TRANSLATION_ENABLED and self.api_base)

    def _endpoint(self) -> str:
        if not self.is_configured:
            raise DefaultServerErrorException(
                "Translation service is not configured. Set TRANSLATION_API_BASE in .env"
            )
        base = self.api_base
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if self.disable_thinking:
            # vLLM / SGLang Qwen3 & Qwen4 compatible thinking switch.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    async def translate(self, request: TranslationRequest) -> TranslationResult:
        src_lang, tgt_lang = resolve_language_pair(
            request.text, request.source_lang, request.target_lang
        )
        if not request.text.strip() or src_lang == tgt_lang:
            return TranslationResult(
                source_text=request.text,
                translated_text=request.text,
                source_lang=src_lang,
                target_lang=tgt_lang,
                model=self.model,
                latency_ms=0.0,
            )

        messages = build_translation_messages(
            request, source_lang=src_lang, target_lang=tgt_lang
        )
        payload = self._build_payload(messages, stream=False)
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                self._endpoint(), headers=self._headers(), json=payload
            )
            if resp.status_code >= 400:
                raise DefaultServerErrorException(
                    f"Translation upstream returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise DefaultServerErrorException("Translation upstream returned no choices")
        raw_content = choices[0].get("message", {}).get("content", "")
        translated = _strip_thinking(str(raw_content))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return TranslationResult(
            source_text=request.text,
            translated_text=translated,
            source_lang=src_lang,
            target_lang=tgt_lang,
            model=str(data.get("model") or self.model),
            latency_ms=round(elapsed_ms, 2),
        )

    async def translate_stream(
        self, request: TranslationRequest
    ) -> AsyncIterator[str]:
        src_lang, tgt_lang = resolve_language_pair(
            request.text, request.source_lang, request.target_lang
        )
        if not request.text.strip() or src_lang == tgt_lang:
            if request.text:
                yield request.text
            return

        messages = build_translation_messages(
            request, source_lang=src_lang, target_lang=tgt_lang
        )
        payload = self._build_payload(messages, stream=True)
        in_think = False
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self._endpoint(), headers=self._headers(), json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise DefaultServerErrorException(
                        f"Translation upstream returned HTTP {resp.status_code}: {body.decode(errors='ignore')[:300]}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}).get("content")
                    if not delta:
                        continue
                    text = str(delta)
                    if "<think>" in text:
                        in_think = True
                        before = text.split("<think>", 1)[0]
                        if before:
                            yield before
                        if "</think>" in text:
                            in_think = False
                            after = text.split("</think>", 1)[1]
                            if after:
                                yield after
                        continue
                    if in_think:
                        if "</think>" in text:
                            in_think = False
                            after = text.split("</think>", 1)[1]
                            if after:
                                yield after
                        continue
                    yield text

    async def complete_json(
        self, *, system_prompt: str, user_prompt: str, max_tokens: int = 1024
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        payload = self._build_payload(
            messages, stream=False, max_tokens=max_tokens, temperature=0.0
        )
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                self._endpoint(), headers=self._headers(), json=payload
            )
            if resp.status_code >= 400:
                raise DefaultServerErrorException(
                    f"LLM upstream returned HTTP {resp.status_code}: {resp.text[:300]}"
                )
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise DefaultServerErrorException("LLM upstream returned empty choices")
        raw = _strip_thinking(str(choices[0].get("message", {}).get("content", "")))
        fence_match = _CODE_FENCE_RE.search(raw)
        candidate = fence_match.group(1) if fence_match else raw
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end >= start:
            candidate = candidate[start : end + 1]
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise DefaultServerErrorException(
                f"LLM returned invalid JSON: {raw[:200]}"
            ) from exc
        if not isinstance(parsed, dict):
            raise DefaultServerErrorException("LLM JSON response must be an object")
        return parsed
