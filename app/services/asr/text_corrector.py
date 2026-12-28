"""Lightweight dialogue-context semantic ASR correction using the configured external LLM."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
import json
import logging
import re
from typing import Any, Awaitable, Callable, Optional, Sequence

from app.services.monitor.scenes import get_scene_profile
from app.services.translation import TranslationService, get_translation_service

logger = logging.getLogger(__name__)

_PUNCT_SPACE_RE = re.compile(r"[\s，。！？、；：,.!?;:\-\(\)\[\]\"'“”‘’]+")

_CORRECTION_SYSTEM_PROMPT = """你是严谨的中文语音识别（ASR）同音别字纠错助手。
结合前文对话上下文与场景提示，只纠正语音转写造成的明显同音/近音别字、方言误听和专有名词错误（如书名、人名、地名、机构名、行业专有词）。
必须严格遵守：
1. 尽量保持原句长度与口语原貌，严禁意译改写、扩写、总结、润色或删减原意；
2. 严禁修改、淡化或删除任何敏感表达（如威胁/自伤/冲突词汇）；
3. 若原句没有明显同音误识、语义不通或你拿不准，必须原样返回原文。
只输出合法 JSON：{"corrected": "纠错后文本"}"""

_BATCH_CORRECTION_SYSTEM_PROMPT = """你是严谨的中文语音识别（ASR）分段同音别字纠错助手。
你会收到前文已转写上下文（history）以及本批待纠错分句列表（items: [{"id": 序号, "text": "原文"}]）。
结合上下文只纠正语音转写造成的明显同音/近音别字、方言误听和专有名词错误，必须严格遵守：
1. 保持每句口语原貌与句数一一对应，严禁合并、拆分、总结或意译改写；
2. 严禁删改或淡化任何敏感词或攻击性表达；
3. 拿不准或本身通顺的句子必须原样返回。
只输出合法 JSON：{"items": [{"id": 序号, "corrected": "纠错后文本"}]}"""

SendFn = Callable[..., Awaitable[None]]


def _join_segments_text(segments: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for seg in segments:
        t = str(seg.get("text") or "")
        if not t:
            continue
        if (
            parts
            and parts[-1][-1].isascii()
            and parts[-1][-1].isalnum()
            and t[0].isascii()
            and t[0].isalnum()
        ):
            parts.append(" ")
        parts.append(t)
    return "".join(parts).strip()


def _is_safe_correction(original: str, candidate: str) -> bool:
    """Reject empty outputs or LLM paraphrases/hallucinations that drift too far in length."""
    cand = (candidate or "").strip()
    if not cand:
        return False
    orig_clean = _PUNCT_SPACE_RE.sub("", original or "")
    cand_clean = _PUNCT_SPACE_RE.sub("", cand)
    if not orig_clean:
        return False
    if not cand_clean:
        return False
    lo = int(len(orig_clean) * 0.55)
    hi = max(int(len(orig_clean) * 1.45) + 6, 20)
    return lo <= len(cand_clean) <= hi


async def correct_utterance_text(
    text: str,
    *,
    history: Sequence[str] = (),
    scene: str = "general",
    hotwords: str = "",
    service: Optional[TranslationService] = None,
) -> tuple[str, bool]:
    """Correct obvious ASR homophone/proper-noun errors for one utterance; fails open."""
    raw = (text or "").strip()
    if len(_PUNCT_SPACE_RE.sub("", raw)) < 4:
        return text, False
    svc = service or get_translation_service()
    if not svc.is_configured:
        return text, False

    profile = get_scene_profile(scene)
    payload: dict[str, Any] = {
        "scene": profile.label,
        "history": [h for h in list(history)[-6:] if h],
        "text": raw,
    }
    if hotwords.strip():
        payload["hotwords"] = hotwords.strip()

    try:
        res = await svc.complete_json(
            system_prompt=_CORRECTION_SYSTEM_PROMPT,
            user_prompt=json.dumps(payload, ensure_ascii=False),
            max_tokens=max(128, min(512, len(raw) * 3)),
        )
    except Exception as exc:
        logger.debug("Realtime ASR semantic correction skipped on error: %s", exc)
        return text, False

    cand = str((res or {}).get("corrected") or "").strip()
    if not cand or cand == raw or not _is_safe_correction(raw, cand):
        return text, False
    return cand, True


async def _correct_segment_batch(
    batch: list[tuple[int, str]],
    *,
    history: list[str],
    scene_label: str,
    hotwords: str,
    svc: TranslationService,
) -> dict[int, str]:
    payload: dict[str, Any] = {
        "scene": scene_label,
        "history": history[-4:],
        "items": [{"id": idx, "text": txt} for idx, txt in batch],
    }
    if hotwords:
        payload["hotwords"] = hotwords
    res = await svc.complete_json(
        system_prompt=_BATCH_CORRECTION_SYSTEM_PROMPT,
        user_prompt=json.dumps(payload, ensure_ascii=False),
        max_tokens=max(256, min(2048, sum(len(t) for _, t in batch) * 3)),
    )
    out: dict[int, str] = {}
    for entry in (res or {}).get("items") or []:
        if isinstance(entry, dict) and entry.get("id") is not None:
            with suppress(TypeError, ValueError):
                out[int(entry["id"])] = str(entry.get("corrected") or "").strip()
    return out


async def correct_transcript_segments(
    segments: list[dict[str, Any]],
    *,
    full_text: str = "",
    scene: str = "general",
    hotwords: str = "",
    batch_size: int = 12,
    service: Optional[TranslationService] = None,
) -> tuple[list[dict[str, Any]], str, int, bool]:
    """Batch-correct offline ASR segments with rolling dialogue context; fails open."""
    svc = service or get_translation_service()
    if not svc.is_configured:
        return segments, full_text, 0, True

    if not segments:
        if not full_text.strip():
            return segments, full_text, 0, False
        corrected, changed = await correct_utterance_text(
            full_text, scene=scene, hotwords=hotwords, service=svc
        )
        return segments, corrected, (1 if changed else 0), False

    profile = get_scene_profile(scene)
    hw = hotwords.strip()
    updated = [dict(seg) for seg in segments]
    non_empty = [
        (i, str(seg.get("text") or "").strip())
        for i, seg in enumerate(updated)
        if len(_PUNCT_SPACE_RE.sub("", str(seg.get("text") or "").strip())) >= 4
    ]

    history: list[str] = []
    corrected_count = 0
    for start in range(0, len(non_empty), max(1, batch_size)):
        chunk = non_empty[start : start + max(1, batch_size)]
        try:
            mapping = await _correct_segment_batch(
                chunk, history=history, scene_label=profile.label, hotwords=hw, svc=svc
            )
        except Exception as exc:
            logger.warning("Offline ASR correction batch failed (keeping raw text): %s", exc)
            return updated, (_join_segments_text(updated) or full_text), corrected_count, True

        for seg_idx, orig_txt in chunk:
            cand = mapping.get(seg_idx, "")
            if cand and cand != orig_txt and _is_safe_correction(orig_txt, cand):
                updated[seg_idx]["raw_text"] = orig_txt
                updated[seg_idx]["text"] = cand
                corrected_count += 1
                history.append(cand)
            else:
                history.append(orig_txt)

    return updated, (_join_segments_text(updated) or full_text), corrected_count, False


class RealtimeTextCorrectionWorker:
    """Bounded async queue worker that emits asr_corrected events without blocking ASR."""

    def __init__(
        self,
        *,
        scene: str = "general",
        hotwords: str = "",
        on_corrected: Optional[Callable[[int, str], None]] = None,
        service: Optional[TranslationService] = None,
    ) -> None:
        self._scene = scene
        self._hotwords = hotwords
        self._on_corrected = on_corrected
        self._service = service
        self._queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(maxsize=32)
        self._done = asyncio.Event()
        self._buffers: dict[int, str] = {}
        self._history: deque[str] = deque(maxlen=6)

    def on_delta(self, utterance: int, delta: str) -> None:
        if delta:
            self._buffers[utterance] = self._buffers.get(utterance, "") + delta

    def on_utterance_end(self, utterance: int) -> None:
        raw = self._buffers.pop(utterance, "").strip()
        if raw:
            with suppress(asyncio.QueueFull):
                self._queue.put_nowait((utterance, raw))

    async def flush(self) -> None:
        for idx in sorted(list(self._buffers.keys())):
            self.on_utterance_end(idx)
        await asyncio.wait_for(self._queue.put(None), 5)
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._done.wait(), 10)

    async def run(self, send_fn: SendFn) -> None:
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    return
                utt_idx, raw = item
                corrected, changed = await correct_utterance_text(
                    raw,
                    history=list(self._history),
                    scene=self._scene,
                    hotwords=self._hotwords,
                    service=self._service,
                )
                self._history.append(corrected if changed else raw)
                if changed:
                    if self._on_corrected is not None:
                        self._on_corrected(utt_idx, corrected)
                    await send_fn(
                        {
                            "type": "asr_corrected",
                            "utterance": utt_idx,
                            "raw_text": raw,
                            "text": corrected,
                            "changed": True,
                        }
                    )
        except Exception as exc:
            logger.warning("Realtime ASR text correction worker error: %s", exc)
        finally:
            self._done.set()
