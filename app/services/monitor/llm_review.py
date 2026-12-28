"""External LLM context verification and anti-hallucination risk guardrails."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from .scenes import get_scene_profile

logger = logging.getLogger(__name__)

_LLM_REVIEW_SYSTEM_PROMPT = """你是一名专业、严谨的司法与监所谈话语音风险研判复核专家。
你会收到一段语音转写文本，以及系统初步检测到的敏感词命中、Jev 声学事件研判和客观声学特征（含信噪比、音量与低清晰度标记）。
请结合完整上下文语义与声学证据进行二次复核，严格遵守以下原则：
1. 语义误报抑制：例如民警政策宣讲、引用规章制度、否定/劝导语境、日常口头禅（如“笑死了”），应判定 is_false_positive=true 并大幅下调风险等级至 none 或 low。
2. 声学音质误报抑制（极其重要）：真实谈话录音常存在“一近一远、一人清晰一人模糊、窄带压缩/底噪偏高（low_clarity_audio=true）”的情况，此时 Jev 声学模型容易把清晰说话人误判为 conflict_shout、把远场模糊说话人误判为 whisper_covert。
   - 若 keyword_hits 为空，且 transcript 为空、极短日常片段或正常谈话内容，且音量并不极端（rms_db < -15），严禁仅凭 Jev 概率猜测“越狱/串供/暴力冲突”或把风险升级到 high/critical！应判定 is_false_positive=true 并降级为 none 或 low。
3. 隐晦/暗语高危场景：仅当 transcript 中有明确可验证的文字证据表明自伤意愿、暗语串供、威胁报复或挟持企图时，才允许提升风险等级并在 implicit_categories 中标出。

请只输出合法 JSON 对象，字段如下：
{
  "confirmed": true/false,
  "is_false_positive": true/false,
  "adjusted_risk_level": "none"|"low"|"medium"|"high"|"critical",
  "adjusted_risk_score": 0到100的数字,
  "implicit_categories": ["仅在文本有明确证据时填写，如 self_harm/collusion/violence_escape/contraband/dorm_bullying/abuse_insult/officer_confrontation/remote_crime_finance/family_crisis/covert"],
  "rationale": "简明中文研判理由（不超过80字）",
  "recommended_action": "处置建议（不超过60字）"
}"""

_TEXTUAL_IMPLICIT_CATS: frozenset[str] = frozenset(
    {
        "self_harm",
        "collusion",
        "violence_escape",
        "contraband",
        "dorm_bullying",
        "abuse_insult",
        "officer_confrontation",
        "remote_crime_finance",
        "family_crisis",
        "covert",
    }
)


def _apply_llm_review(
    base_assessment: dict[str, Any],
    review: dict[str, Any],
    *,
    snippet: str,
    keyword_hits: list[dict[str, Any]],
    acoustic_features: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from .fusion import RISK_ORDER, _add_cat, score_to_risk_level

    updated = dict(base_assessment)
    categories = list(updated.get("categories") or [])
    reasons = list(updated.get("reasons") or [])

    base_score = float(base_assessment.get("risk_score") or 0.0)
    base_level = str(base_assessment.get("risk_level") or "none")
    raw_implicit = [
        str(c).strip() for c in (review.get("implicit_categories") or []) if str(c).strip()
    ]
    insufficient_text = (not keyword_hits) and (len(snippet) < 12)
    low_clarity_no_kw = bool(acoustic_features.get("low_clarity_audio")) and (not keyword_hits)
    has_concrete_textual_implicit = len(snippet) >= 15 and any(
        c in _TEXTUAL_IMPLICIT_CATS for c in raw_implicit
    )

    parsed_score: Optional[float] = None
    try:
        if review.get("adjusted_risk_score") is not None:
            parsed_score = round(min(100.0, max(0.0, float(review["adjusted_risk_score"]))), 2)
    except (TypeError, ValueError):
        parsed_score = None

    adj_level = str(review.get("adjusted_risk_level") or "").strip().lower()
    block_escalation = insufficient_text or (
        low_clarity_no_kw and not has_concrete_textual_implicit
    )
    if block_escalation:
        if parsed_score is not None and parsed_score > base_score:
            parsed_score = base_score
        if adj_level in RISK_ORDER and RISK_ORDER[adj_level] > RISK_ORDER.get(base_level, 0):
            adj_level = base_level

    if adj_level in RISK_ORDER:
        updated["risk_level"] = adj_level
    if parsed_score is not None:
        updated["risk_score"] = parsed_score
        if adj_level not in RISK_ORDER:
            updated["risk_level"] = score_to_risk_level(parsed_score)

    implicit_cats = [] if block_escalation else raw_implicit
    for cat in implicit_cats:
        _add_cat(categories, cat)
    updated["categories"] = categories

    rationale = str(review.get("rationale") or "").strip()
    if rationale:
        reasons.append(f"大模型语义复核：{rationale}")
        updated["reasons"] = reasons
        updated["summary"] = (
            f"大模型复核判定误报并降级：{rationale}"
            if review.get("is_false_positive")
            else "；".join(reasons[:4])
        )

    rec_action = str(review.get("recommended_action") or "").strip()
    if rec_action:
        updated["recommended_action"] = rec_action

    review_meta = {
        "applied": True,
        "confirmed": bool(review.get("confirmed", not review.get("is_false_positive", False))),
        "is_false_positive": bool(review.get("is_false_positive", False)),
        "adjusted_risk_level": updated["risk_level"],
        "adjusted_risk_score": updated["risk_score"],
        "implicit_categories": implicit_cats,
        "rationale": rationale,
    }
    return updated, review_meta


async def review_with_llm(
    *,
    text: str,
    keyword_hits: list[dict[str, Any]],
    jev_results: dict[str, Any],
    acoustic_features: dict[str, Any],
    base_assessment: dict[str, Any],
    scene: str = "general",
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Use external OpenAI-compatible LLM (Qwen3.8-Flash / Qwen4) for scene-aware risk review."""
    from app.services.translation import get_translation_service

    svc = get_translation_service()
    if not svc.is_configured:
        return base_assessment, None

    snippet = (text or "").strip()[:3000]
    if not snippet and not jev_results:
        return base_assessment, None

    profile = get_scene_profile(scene)
    user_payload = {
        "scene": profile.name,
        "scene_label": profile.label,
        "transcript": snippet,
        "keyword_hits": [
            {
                "word": h.get("word"),
                "matched_text": h.get("matched_text"),
                "category": h.get("category"),
                "severity": h.get("severity"),
                "excerpt": h.get("excerpt"),
            }
            for h in keyword_hits[:20]
        ],
        "jev_results": jev_results,
        "acoustic_summary": {
            "rms_db": acoustic_features.get("rms_db"),
            "peak_db": acoustic_features.get("peak_db"),
            "noise_floor_db": acoustic_features.get("noise_floor_db"),
            "estimated_snr_db": acoustic_features.get("estimated_snr_db"),
            "low_clarity_audio": acoustic_features.get("low_clarity_audio", False),
            "jev_reliability": (
                "low_clarity_narrowband_or_noisy"
                if acoustic_features.get("low_clarity_audio", False)
                else "normal"
            ),
            "anomalies": acoustic_features.get("anomalies", []),
        },
        "base_assessment": {
            "risk_level": base_assessment.get("risk_level"),
            "risk_score": base_assessment.get("risk_score"),
            "categories": base_assessment.get("categories"),
            "reasons": base_assessment.get("reasons", [])[:8],
        },
    }

    try:
        system_prompt = (
            f"{_LLM_REVIEW_SYSTEM_PROMPT}\n\n"
            f"当前监控场景【{profile.label}】专项判别规则：\n{profile.prompt_guidance}"
        )
        review = await svc.complete_json(
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            max_tokens=512,
        )
    except Exception as exc:
        logger.warning("LLM risk review failed (falling back to rule/Jev fusion): %s", exc)
        return base_assessment, {"error": str(exc), "applied": False}

    if not isinstance(review, dict):
        return base_assessment, None

    return _apply_llm_review(
        base_assessment,
        review,
        snippet=snippet,
        keyword_hits=keyword_hits,
        acoustic_features=acoustic_features,
    )
