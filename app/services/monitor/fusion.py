"""Multi-signal risk fusion engine + optional external LLM context verification."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

RISK_ORDER: dict[str, int] = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}

_KEYWORD_SEVERITY_WEIGHT: dict[str, float] = {
    "critical": 58.0,
    "high": 40.0,
    "medium": 22.0,
    "low": 12.0,
}

_ANOMALY_WEIGHTS: dict[str, tuple[float, str, str]] = {
    "sudden_loud_spike": (15.0, "conflict", "检测到音量骤升（突发大喊或拍击声）"),
    "audio_clipping": (10.0, "audio_quality", "音频削波失真严重（疑似贴麦喊叫或吹麦）"),
    "mic_muted_or_dead": (22.0, "audio_quality", "录音持续静默或采集信号丢失"),
    "prolonged_silence": (8.0, "audio_quality", "检测到长时间异常静默"),
    "abnormally_fast_speech": (8.0, "emotion", "语速异常偏快（情绪紧张/激动）"),
    "heavy_speaker_overlap": (12.0, "conflict", "多人抢话/声音重叠严重"),
    "frequent_interruption": (10.0, "conflict", "对话轮转频繁打断"),
}

_RECOMMENDED_ACTIONS: dict[str, str] = {
    "none": "正常记录，无需人工干预。",
    "low": "继续监听并留痕，关注后续情绪与对话走向。",
    "medium": "提示值守人员关注当前录音通道，必要时进行语音回听复核。",
    "high": "立即推送预警至值守台并人工介入核查，留存对应音频证据。",
    "critical": "最高级别紧急预警：立即联动现场处置人员介入，并锁定完整原始录音证据。",
}


def risk_level_meets_threshold(level: str, threshold: str) -> bool:
    return RISK_ORDER.get(level, 0) >= RISK_ORDER.get(threshold, 2)


def score_to_risk_level(score: float) -> str:
    if score >= 80.0:
        return "critical"
    if score >= 60.0:
        return "high"
    if score >= 35.0:
        return "medium"
    if score >= 15.0:
        return "low"
    return "none"


def _add_cat(categories: list[str], cat: str) -> None:
    if cat and cat not in categories:
        categories.append(cat)


def _score_keywords(
    hits: list[dict[str, Any]], categories: list[str], reasons: list[str]
) -> float:
    kw_score = 0.0
    seen_words: set[str] = set()
    for hit in hits:
        sev = str(hit.get("severity") or "medium").lower()
        base_w = _KEYWORD_SEVERITY_WEIGHT.get(sev, 20.0)
        word = str(hit.get("word") or "")
        cat = str(hit.get("category") or "keyword")
        _add_cat(categories, cat)
        if word in seen_words:
            kw_score += base_w * 0.25
        else:
            seen_words.add(word)
            kw_score += base_w
            match_type = "同音模糊" if hit.get("match_type") == "pinyin" else "精确"
            reasons.append(
                f"命中[{cat}/{sev}]敏感词“{word}”（{match_type}匹配：{hit.get('matched_text', word)}）"
            )
    return min(82.0, kw_score)


def _noul_prob(jev: dict[str, Any], key: str) -> float:
    entry = jev.get(key)
    if not isinstance(entry, dict):
        return 0.0
    raw = entry.get("yes_prob")
    if raw is not None:
        return float(raw)
    return 0.7 if entry.get("label") == "yes" else 0.0


def _score_jev_signals(
    jev: dict[str, Any],
    acoustic: dict[str, Any],
    has_keywords: bool,
    categories: list[str],
    reasons: list[str],
) -> float:
    score = 0.0
    rms_db = float(acoustic["rms_db"]) if acoustic.get("rms_db") is not None else None
    peak_db = float(acoustic["peak_db"]) if acoustic.get("peak_db") is not None else None
    low_clarity = bool(acoustic.get("low_clarity_audio", False))
    is_loud = rms_db is not None and peak_db is not None and rms_db >= -15.0 and peak_db >= -2.0
    # Damp uncorroborated Jev heads on low-SNR / 8kHz narrowband / near-far-field recordings
    trust = 0.42 if (low_clarity and not has_keywords and not is_loud) else 1.0

    emo_entry = jev.get("emotion_state")
    emo = str(emo_entry.get("label") or "").lower() if isinstance(emo_entry, dict) else ""
    emo_conf = float(emo_entry.get("confidence") or 0.0) if isinstance(emo_entry, dict) else 0.0

    conflict_p = _noul_prob(jev, "conflict_shout")
    whisper_p = _noul_prob(jev, "whisper_covert")
    near_far_conflict = (not has_keywords) and conflict_p >= 0.65 and whisper_p >= 0.60
    calm_quiet_conflict = (
        (not has_keywords) and emo == "calm" and emo_conf >= 0.45 and rms_db is not None and rms_db < -16.5
    )

    if conflict_p >= 0.6:
        w = (25.0 + 25.0 * (conflict_p - 0.6) / 0.4) * trust
        if near_far_conflict:
            w *= 0.45
        if calm_quiet_conflict:
            w *= 0.40
        score += w
        if w >= 15.0:
            _add_cat(categories, "conflict")
            reasons.append(f"Jev 声学研判检测到激烈争吵/吼叫（概率 {conflict_p:.2f}）")

    distress_p = _noul_prob(jev, "distress_cry")
    if distress_p >= 0.6:
        score += (35.0 + 25.0 * (distress_p - 0.6) / 0.4) * (0.70 if trust < 1.0 else 1.0)
        _add_cat(categories, "distress")
        reasons.append(f"Jev 声学研判检测到哭泣/尖叫/呼救（概率 {distress_p:.2f}）")

    aggression_p = _noul_prob(jev, "verbal_aggression")
    if aggression_p >= 0.65:
        w = (22.0 + 20.0 * (aggression_p - 0.65) / 0.35) * trust
        if calm_quiet_conflict:
            w *= 0.40
        score += w
        if w >= 14.0:
            _add_cat(categories, "abuse_insult")
            reasons.append(f"Jev 声学研判检测到辱骂/恶狠恐吓语气（概率 {aggression_p:.2f}）")

    abnormal_p = _noul_prob(jev, "abnormal_sound")
    if abnormal_p >= 0.6:
        w = (24.0 + 20.0 * (abnormal_p - 0.6) / 0.4) * trust
        score += w
        if w >= 15.0:
            _add_cat(categories, "abnormal_sound")
            reasons.append(f"Jev 声学研判检测到拍桌/撞击/异响（概率 {abnormal_p:.2f}）")

    whisper_thresh = 0.90 if (low_clarity and not has_keywords) else 0.78
    if whisper_p >= whisper_thresh and not near_far_conflict:
        w = (20.0 + 15.0 * (whisper_p - whisper_thresh) / max(0.05, 1.0 - whisper_thresh)) * trust
        score += w
        if w >= 14.0:
            _add_cat(categories, "covert")
            reasons.append(f"Jev 声学研判检测到刻意耳语/低声密谋（概率 {whisper_p:.2f}）")

    tamper_p = _noul_prob(jev, "tamper_masking")
    if tamper_p >= 0.6:
        w = (24.0 + 18.0 * (tamper_p - 0.6) / 0.4) * trust
        score += w
        if w >= 15.0:
            _add_cat(categories, "tamper")
            reasons.append(f"Jev 声学研判检测到吹麦/遮挡麦克风干扰（概率 {tamper_p:.2f}）")

    if isinstance(emo_entry, dict):
        if emo in {"angry", "fearful"} and emo_conf >= 0.55:
            score += 18.0 * trust
            if trust >= 0.8 or emo_conf >= 0.8:
                _add_cat(categories, "emotion")
                reasons.append(f"Jev 情绪识别为高风险情绪 {emo}（置信度 {emo_conf:.2f}）")
        elif emo in {"sad", "anxious"} and emo_conf >= 0.65:
            score += 10.0 * trust
            if trust >= 0.8:
                _add_cat(categories, "emotion")
                reasons.append(f"Jev 情绪识别为负面情绪 {emo}（置信度 {emo_conf:.2f}）")

    quality_entry = jev.get("audio_quality")
    if isinstance(quality_entry, dict) and quality_entry.get("score") is not None:
        q_score = float(quality_entry["score"])
        if q_score <= 2.0:
            score += 18.0
            _add_cat(categories, "audio_quality")
            reasons.append(f"Jev 音质完整性评分过低（{q_score:.2f}/5），疑似录音异常或遮挡")

    sev_entry = jev.get("risk_severity")
    if isinstance(sev_entry, dict) and sev_entry.get("score") is not None:
        r_score = float(sev_entry["score"])
        if r_score >= 4.2:
            score += 42.0
            _add_cat(categories, "jev_risk")
            reasons.append(f"Jev 综合安全风险评分极高（{r_score:.2f}/5）")
        elif r_score >= 3.4:
            score += 24.0
            _add_cat(categories, "jev_risk")
            reasons.append(f"Jev 综合安全风险评分偏高（{r_score:.2f}/5）")

    return score


def evaluate_risk(
    *,
    keyword_hits: Optional[list[dict[str, Any]]] = None,
    jev_results: Optional[dict[str, Any]] = None,
    acoustic_features: Optional[dict[str, Any]] = None,
    text: str = "",
) -> dict[str, Any]:
    """Fuse sensitive keywords, Jev acoustic decisions, and objective acoustic features."""
    hits = list(keyword_hits or [])
    jev = dict(jev_results or {})
    acoustic = dict(acoustic_features or {})

    categories: list[str] = []
    reasons: list[str] = []
    score = _score_keywords(hits, categories, reasons)
    score += _score_jev_signals(jev, acoustic, bool(hits), categories, reasons)

    for anom in acoustic.get("anomalies") or []:
        entry = _ANOMALY_WEIGHTS.get(str(anom))
        if entry is not None:
            w, cat, desc = entry
            score += w
            _add_cat(categories, cat)
            reasons.append(desc)

    final_score = round(min(100.0, max(0.0, score)), 2)
    level = score_to_risk_level(final_score)
    summary = "；".join(reasons[:4]) if reasons else "未发现明显风险信号。"

    return {
        "risk_score": final_score,
        "risk_level": level,
        "categories": categories,
        "reasons": reasons,
        "summary": summary,
        "recommended_action": _RECOMMENDED_ACTIONS[level],
    }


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
  "implicit_categories": ["仅在文本有明确证据时填写，如 self_harm/collusion/violence_escape/contraband"],
  "rationale": "简明中文研判理由（不超过80字）",
  "recommended_action": "处置建议（不超过60字）"
}"""


_TEXTUAL_IMPLICIT_CATS: frozenset[str] = frozenset(
    {
        "self_harm",
        "collusion",
        "violence_escape",
        "contraband",
        "officer_confrontation",
        "remote_crime_finance",
        "family_crisis",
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
    if insufficient_text or (low_clarity_no_kw and not has_concrete_textual_implicit):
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

    implicit_cats = [] if insufficient_text else raw_implicit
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
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Use external OpenAI-compatible LLM (Qwen3.8-Flash / Qwen4) for false-positive suppression & implicit risk review."""
    from app.services.translation import get_translation_service

    svc = get_translation_service()
    if not svc.is_configured:
        return base_assessment, None

    snippet = (text or "").strip()[:3000]
    if not snippet and not jev_results:
        return base_assessment, None

    user_payload = {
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
        review = await svc.complete_json(
            system_prompt=_LLM_REVIEW_SYSTEM_PROMPT,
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
