"""Lightweight zero-VRAM LLM inline prosody annotator for Fun-CosyVoice3 zero-shot.

Inserts natural paralinguistic micro-tags ([breath], [sigh], [laughter], [cough],
and <strong>...</strong>) strictly within existing text without modifying a single
character of the actual words or overwriting zero-shot speaker cadence with instruct2.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from app.services.translation import TranslationService, get_translation_service

logger = logging.getLogger(__name__)

_ALLOWED_TAGS_RE = re.compile(
    r"\[(?:breath|quick_breath|sigh|laughter|cough)\]|</?strong>",
    flags=re.IGNORECASE,
)
_SOUND_TAG_RE = re.compile(
    r"\[(?:quick_breath|sigh|laughter)\]",
    flags=re.IGNORECASE,
)
_STRONG_WRAPPER_RE = re.compile(r"<strong>(.*?)</strong>", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_SYSTEM_PROMPT = (
    "你是一位追求克制、自然、真实口语感的语音合成韵律编辑。\n"
    "你的任务是为待合成语音文本按需添加极少量的 CosyVoice3 细粒度微标签。\n"
    "仅允许以下 4 种标签：\n"
    "- [quick_breath] ：极轻短换气（仅用于超过 28 字长句的自然分句处，禁止插在短句中）\n"
    "- <strong>重点词</strong> ：自然重音（仅包裹同一短句内 2~5 个关键实词，且不得跨越标点）\n"
    "- [sigh] ：极轻叹息（仅当语义明确表达深刻愧疚、沮丧或沉重无奈时使用）\n"
    "- [laughter] ：轻笑（仅当语义明确表达喜悦、轻松或自嘲时使用）\n\n"
    "严格准则：\n"
    "1. 宁缺毋滥、高度克制：日常对话、正式陈述、公文通知、短句（<25字）不需要刻意表演，"
    "请直接原封不动返回原文（0 个标签）！\n"
    "2. 绝不允许添加 [cough] 或长 [breath]，也绝不允许修改、增删、改写原句中的任何一个字、数字或标点。\n"
    "3. 必须严格返回 JSON：{\"annotated_text\": \"标注后的文本\"}。"
)


def has_inline_prosody_tags(text: str) -> bool:
    return bool(_ALLOWED_TAGS_RE.search(text or ""))


def _strip_tags_and_space(text: str) -> str:
    without_tags = _ALLOWED_TAGS_RE.sub("", text or "")
    return _WHITESPACE_RE.sub("", without_tags)


def _normalize_tag_casing(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return match.group(0).lower()

    return _ALLOWED_TAGS_RE.sub(_repl, text)


def validate_annotated_text(original: str, candidate: str) -> Optional[str]:
    """Ensure candidate contains only valid inline tags and zero text alterations."""
    if not candidate or not candidate.strip():
        return None
    # Strip any accidental tags outside the allowed set by comparing stripped text.
    if _strip_tags_and_space(candidate) != _strip_tags_and_space(original):
        return None
    normalized = _normalize_tag_casing(candidate.strip())
    # Verify <strong> and </strong> are balanced and don't nest.
    depth = 0
    for token in re.findall(r"</?strong>", normalized):
        if token == "<strong>":
            depth += 1
            if depth > 1:
                return None
        else:
            depth -= 1
            if depth < 0:
                return None
    if depth != 0:
        return None
    return normalized


def balance_strong_tags_across_chunks(chunks: list[str]) -> list[str]:
    """Ensure <strong>...</strong> stays balanced within each chunk after sentence splitting."""
    if not chunks:
        return chunks
    fixed: list[str] = []
    in_strong = False
    for chunk in chunks:
        cur = ("<strong>" + chunk) if in_strong else chunk
        opens = len(re.findall(r"<strong>", cur, flags=re.IGNORECASE))
        closes = len(re.findall(r"</strong>", cur, flags=re.IGNORECASE))
        if opens > closes:
            cur = cur + ("</strong>" * (opens - closes))
            in_strong = True
        elif closes > opens:
            # Strip stray leading unmatched closing tags safely
            diff = closes - opens
            for _ in range(diff):
                cur = re.sub(r"</strong>", "", cur, count=1, flags=re.IGNORECASE)
            in_strong = False
        else:
            in_strong = False
        fixed.append(cur)
    return fixed


def _cap_prosody_density(annotated: str) -> str:
    """Enforce strict paralinguistic tag restraint so LLM prosody never sounds theatrical."""
    out = re.sub(r"\[cough\]", "", annotated, flags=re.IGNORECASE)
    out = re.sub(r"\[breath\]", "[quick_breath]", out, flags=re.IGNORECASE)
    plain_len = len(_strip_tags_and_space(out))
    if plain_len < 28:
        out = re.sub(r"\[quick_breath\]", "", out, flags=re.IGNORECASE)

    max_sounds = 0 if plain_len < 14 else max(1, plain_len // 35)
    sound_seen = 0

    def _keep_sound(match: re.Match[str]) -> str:
        nonlocal sound_seen
        sound_seen += 1
        return match.group(0) if sound_seen <= max_sounds else ""

    out = _SOUND_TAG_RE.sub(_keep_sound, out)

    max_strong = 0 if plain_len < 12 else max(1, plain_len // 25)
    strong_seen = 0

    def _keep_strong(match: re.Match[str]) -> str:
        nonlocal strong_seen
        strong_seen += 1
        return match.group(0) if strong_seen <= max_strong else match.group(1)

    return _STRONG_WRAPPER_RE.sub(_keep_strong, out)


async def annotate_inline_prosody(
    text: str,
    *,
    service: Optional[TranslationService] = None,
) -> str:
    """Optionally enrich text with subtle inline CosyVoice3 micro-tags via configured LLM."""
    cleaned = (text or "").strip()
    if len(cleaned) < 8 or has_inline_prosody_tags(cleaned):
        return cleaned

    mt_service = service if service is not None else get_translation_service()
    if not mt_service.is_configured:
        return cleaned

    try:
        resp = await mt_service.complete_json(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=f"请为以下待合成文本标注自然句内微动作标签：\n{cleaned}",
            max_tokens=min(2048, max(256, len(cleaned) * 3)),
        )
        candidate = str(resp.get("annotated_text") or "")
        validated = validate_annotated_text(cleaned, candidate)
        if validated is None:
            logger.debug(
                "Rejected LLM prosody annotation due to text/tag mismatch; using original text"
            )
            return cleaned
        capped = _cap_prosody_density(validated)
        final = validate_annotated_text(cleaned, capped)
        return final if final is not None else cleaned
    except Exception as exc:
        logger.warning("Auto prosody annotation failed; falling back to raw text: %s", exc)
        return cleaned
