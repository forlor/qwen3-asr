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

    score = 0.0
    categories: list[str] = []
    reasons: list[str] = []

    def _add_cat(cat: str) -> None:
        if cat and cat not in categories:
            categories.append(cat)

    # 1) Keyword signals (capped so repeated minor hits don't artificially hit 100 alone)
    kw_score = 0.0
    seen_kw_words: set[str] = set()
    for hit in hits:
        sev = str(hit.get("severity") or "medium").lower()
        base_w = _KEYWORD_SEVERITY_WEIGHT.get(sev, 20.0)
        word = str(hit.get("word") or "")
        cat = str(hit.get("category") or "keyword")
        _add_cat(cat)
        if word in seen_kw_words:
            kw_score += base_w * 0.25
        else:
            seen_kw_words.add(word)
            kw_score += base_w
            match_type = "同音模糊" if hit.get("match_type") == "pinyin" else "精确"
            reasons.append(
                f"命中[{cat}/{sev}]敏感词“{word}”（{match_type}匹配：{hit.get('matched_text', word)}）"
            )
    score += min(82.0, kw_score)

    # 2) Jev paralinguistic & audio-event signals
    def _noul_prob(key: str) -> float:
        entry = jev.get(key)
        if not isinstance(entry, dict):
            return 0.0
        prob = float(entry.get("yes_prob") or 0.0)
        if entry.get("label") == "yes" and prob < 0.65:
            prob = max(prob, 0.7)
        return prob

    conflict_p = _noul_prob("conflict_shout")
    if conflict_p >= 0.6:
        score += 25.0 + 25.0 * (conflict_p - 0.6) / 0.4
        _add_cat("conflict")
        reasons.append(f"Jev 声学研判检测到激烈争吵/吼叫（概率 {conflict_p:.2f}）")

    distress_p = _noul_prob("distress_cry")
    if distress_p >= 0.6:
        score += 35.0 + 25.0 * (distress_p - 0.6) / 0.4
        _add_cat("distress")
        reasons.append(f"Jev 声学研判检测到哭泣/尖叫/呼救（概率 {distress_p:.2f}）")

    abnormal_p = _noul_prob("abnormal_sound")
    if abnormal_p >= 0.6:
        score += 24.0 + 20.0 * (abnormal_p - 0.6) / 0.4
        _add_cat("abnormal_sound")
        reasons.append(f"Jev 声学研判检测到拍桌/撞击/异响（概率 {abnormal_p:.2f}）")

    whisper_p = _noul_prob("whisper_covert")
    if whisper_p >= 0.78:
        score += 20.0 + 15.0 * (whisper_p - 0.78) / 0.22
        _add_cat("covert")
        reasons.append(f"Jev 声学研判检测到刻意耳语/低声密谋（概率 {whisper_p:.2f}）")

    tamper_p = _noul_prob("tamper_masking")
    if tamper_p >= 0.6:
        score += 24.0 + 18.0 * (tamper_p - 0.6) / 0.4
        _add_cat("tamper")
        reasons.append(f"Jev 声学研判检测到吹麦/遮挡麦克风干扰（概率 {tamper_p:.2f}）")

    emotion_entry = jev.get("emotion_state")
    if isinstance(emotion_entry, dict):
        emo = str(emotion_entry.get("label") or "").lower()
        emo_conf = float(emotion_entry.get("confidence") or 0.0)
        if emo in {"angry", "fearful"} and emo_conf >= 0.55:
            score += 18.0
            _add_cat("emotion")
            reasons.append(f"Jev 情绪识别为高风险情绪 {emo}（置信度 {emo_conf:.2f}）")
        elif emo in {"sad", "anxious"} and emo_conf >= 0.65:
            score += 10.0
            _add_cat("emotion")
            reasons.append(f"Jev 情绪识别为负面情绪 {emo}（置信度 {emo_conf:.2f}）")

    quality_entry = jev.get("audio_quality")
    if isinstance(quality_entry, dict) and quality_entry.get("score") is not None:
        q_score = float(quality_entry["score"])
        if q_score <= 2.0:
            score += 18.0
            _add_cat("audio_quality")
            reasons.append(f"Jev 音质完整性评分过低（{q_score:.2f}/5），疑似录音异常或遮挡")

    sev_entry = jev.get("risk_severity")
    if isinstance(sev_entry, dict) and sev_entry.get("score") is not None:
        r_score = float(sev_entry["score"])
        if r_score >= 4.2:
            score += 42.0
            _add_cat("jev_risk")
            reasons.append(f"Jev 综合安全风险评分极高（{r_score:.2f}/5）")
        elif r_score >= 3.4:
            score += 24.0
            _add_cat("jev_risk")
            reasons.append(f"Jev 综合安全风险评分偏高（{r_score:.2f}/5）")

    # 3) Objective acoustic anomalies
    for anom in acoustic.get("anomalies") or []:
        entry = _ANOMALY_WEIGHTS.get(str(anom))
        if entry is None:
            continue
        w, cat, desc = entry
        score += w
        _add_cat(cat)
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
你会收到一段语音转写文本，以及系统初步检测到的敏感词命中、Jev 声学事件研判和客观声学特征。
请结合完整上下文语义与声学证据进行二次复核，严格区分：
1. 误报场景：例如民警政策宣讲、引用规章制度、否定/劝导语境、日常口头禅（如“笑死了”），应判定 is_false_positive=true 并大幅下调风险等级。
2. 隐晦/暗语高危场景：即使未命中显式敏感词，但文本中存在隐晦自伤意愿、暗语串供、威胁报复或挟持企图，也应提升风险等级并在 implicit_categories 中标出。

请只输出合法 JSON 对象，字段如下：
{
  "confirmed": true/false,
  "is_false_positive": true/false,
  "adjusted_risk_level": "none"|"low"|"medium"|"high"|"critical",
  "adjusted_risk_score": 0到100的数字,
  "implicit_categories": ["可选隐晦风险类别，如 self_harm/collusion/violence_escape/contraband"],
  "rationale": "简明中文研判理由（不超过80字）",
  "recommended_action": "处置建议（不超过60字）"
}"""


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
        "acoustic_anomalies": acoustic_features.get("anomalies", []),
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

    updated = dict(base_assessment)
    categories = list(updated.get("categories") or [])
    reasons = list(updated.get("reasons") or [])

    adj_level = str(review.get("adjusted_risk_level") or "").strip().lower()
    if adj_level in RISK_ORDER:
        updated["risk_level"] = adj_level
    raw_adj_score = review.get("adjusted_risk_score")
    try:
        if raw_adj_score is not None:
            updated["risk_score"] = round(
                min(100.0, max(0.0, float(raw_adj_score))), 2
            )
            if adj_level not in RISK_ORDER:
                updated["risk_level"] = score_to_risk_level(updated["risk_score"])
    except (TypeError, ValueError):
        pass

    for cat in review.get("implicit_categories") or []:
        cat_str = str(cat).strip()
        if cat_str and cat_str not in categories:
            categories.append(cat_str)
    updated["categories"] = categories

    rationale = str(review.get("rationale") or "").strip()
    if rationale:
        reasons.append(f"大模型语义复核：{rationale}")
        updated["reasons"] = reasons
        if review.get("is_false_positive"):
            updated["summary"] = f"大模型复核判定误报并降级：{rationale}"
        else:
            updated["summary"] = "；".join(reasons[:4])

    rec_action = str(review.get("recommended_action") or "").strip()
    if rec_action:
        updated["recommended_action"] = rec_action

    review_meta = {
        "applied": True,
        "confirmed": bool(review.get("confirmed", not review.get("is_false_positive", False))),
        "is_false_positive": bool(review.get("is_false_positive", False)),
        "adjusted_risk_level": updated["risk_level"],
        "adjusted_risk_score": updated["risk_score"],
        "implicit_categories": review.get("implicit_categories") or [],
        "rationale": rationale,
    }
    return updated, review_meta
