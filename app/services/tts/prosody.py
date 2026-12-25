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
    r"\[(?:breath|sigh|laughter|cough)\]|</?strong>",
    flags=re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")

_SYSTEM_PROMPT = (
    "你是一位语音合成自然度优化专家。"
    "你的任务是为待合成语音文本添加极少量、自然的句内微动作与重音标签，供 CosyVoice3 zero-shot 使用。\n"
    "允许使用的标签仅有以下 5 种：\n"
    "- [breath] ：自然换气或句间短停顿\n"
    "- [sigh] ：轻声叹气（仅用于明显愧疚、无奈、遗憾、沮丧语境）\n"
    "- [laughter] ：轻笑（仅用于明显开心、自嘲、缓和气氛语境）\n"
    "- [cough] ：轻咳（仅极少用于尴尬或停顿提示）\n"
    "- <strong>重点词</strong> ：重读强调（仅包裹同一短句内 2~8 个不含标点的关键词）\n\n"
    "严格规则：\n"
    "1. 绝不允许修改、增删、改写原句中的任何一个文字、数字或标点。\n"
    "2. 宁缺毋滥：每 1~2 句话最多插入 1~2 处微标签；平铺直叙无需强加，直接返回原文。\n"
    "3. <strong>...</strong> 绝对不能跨越标点符号（如逗号、句号）。\n"
    "4. 必须严格返回 JSON：{\"annotated_text\": \"标注后的文本\"}。"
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
        return validated
    except Exception as exc:
        logger.warning("Auto prosody annotation failed; falling back to raw text: %s", exc)
        return cleaned
