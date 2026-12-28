"""Multi-signal risk fusion engine + optional external LLM context verification."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .llm_review import review_with_llm
from .scenes import get_scene_profile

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


def _is_loud_or_surge(
    acoustic: dict[str, Any], rms_db: Optional[float], peak_db: Optional[float]
) -> bool:
    if rms_db is None or peak_db is None:
        return False
    if rms_db >= -15.0 and peak_db >= -2.0:
        return True
    delta = acoustic.get("relative_rms_delta_db")
    return bool(
        delta is not None and float(delta) >= 5.5 and rms_db >= -20.0 and peak_db >= -3.5
    )


def _compute_base_trust(
    jev: dict[str, Any],
    low_clarity: bool,
    *,
    has_keywords: bool,
    is_loud: bool,
) -> float:
    """Damp uncorroborated Jev drift on low-SNR/narrowband or normal_speech clips."""
    trust = 0.42 if (low_clarity and not has_keywords and not is_loud) else 1.0
    scene_entry = jev.get("acoustic_scene")
    if isinstance(scene_entry, dict):
        sc_label = str(scene_entry.get("label") or "").lower()
        sc_conf = float(scene_entry.get("confidence") or 0.0)
        if sc_label == "normal_speech" and sc_conf >= 0.55 and not has_keywords and not is_loud:
            trust *= 0.50
    return trust


def _score_jev_signals(
    jev: dict[str, Any],
    acoustic: dict[str, Any],
    has_keywords: bool,
    categories: list[str],
    reasons: list[str],
    *,
    scene: str = "general",
) -> float:
    score = 0.0
    profile = get_scene_profile(scene)
    rms_db = float(acoustic["rms_db"]) if acoustic.get("rms_db") is not None else None
    peak_db = float(acoustic["peak_db"]) if acoustic.get("peak_db") is not None else None
    low_clarity = bool(acoustic.get("low_clarity_audio", False))
    is_loud = _is_loud_or_surge(acoustic, rms_db, peak_db)
    trust = _compute_base_trust(jev, low_clarity, has_keywords=has_keywords, is_loud=is_loud)

    has_impact = bool(acoustic.get("transient_impact_detected", False))
    has_blow = bool(acoustic.get("mic_blow_detected", False))
    rel_delta = acoustic.get("relative_rms_delta_db")
    has_whisper_drop = bool(
        rel_delta is not None and float(rel_delta) <= -7.0 and rms_db is not None and rms_db <= -24.0
    )

    emo_entry = jev.get("emotion_state")
    emo = str(emo_entry.get("label") or "").lower() if isinstance(emo_entry, dict) else ""
    emo_conf = float(emo_entry.get("confidence") or 0.0) if isinstance(emo_entry, dict) else 0.0

    conflict_p = _noul_prob(jev, "conflict_shout")
    whisper_p = _noul_prob(jev, "whisper_covert")
    near_far_conflict = (not has_keywords) and conflict_p >= 0.65 and whisper_p >= 0.60
    calm_quiet_conflict = (
        (not has_keywords) and emo == "calm" and emo_conf >= 0.45 and rms_db is not None and rms_db < -16.5
    )

    # Deduplicate collinear conflict_shout & verbal_aggression (take max instead of double-counting)
    w_conflict = 0.0
    if conflict_p >= 0.6:
        w = (25.0 + 25.0 * (conflict_p - 0.6) / 0.4) * trust * profile.conflict_weight_scale
        if near_far_conflict:
            w *= 0.45
        if calm_quiet_conflict:
            w *= 0.40
        w_conflict = w

    aggression_p = _noul_prob(jev, "verbal_aggression")
    w_aggression = 0.0
    if aggression_p >= 0.65:
        w = (22.0 + 20.0 * (aggression_p - 0.65) / 0.35) * trust * profile.conflict_weight_scale
        if calm_quiet_conflict:
            w *= 0.40
        w_aggression = w

    if w_conflict > 0 or w_aggression > 0:
        score += max(w_conflict, w_aggression)
        if w_conflict >= 15.0:
            _add_cat(categories, "conflict")
            reasons.append(f"Jev 声学研判检测到激烈争吵/吼叫（概率 {conflict_p:.2f}）")
        if w_aggression >= 14.0 and w_aggression >= w_conflict:
            _add_cat(categories, "abuse_insult")
            reasons.append(f"Jev 声学研判检测到辱骂/恶狠恐吓语气（概率 {aggression_p:.2f}）")

    distress_p = _noul_prob(jev, "distress_cry")
    if distress_p >= 0.6:
        score += (35.0 + 25.0 * (distress_p - 0.6) / 0.4) * (0.70 if trust < 1.0 else 1.0)
        _add_cat(categories, "distress")
        reasons.append(f"Jev 声学研判检测到哭泣/尖叫/呼救（概率 {distress_p:.2f}）")

    abnormal_p = _noul_prob(jev, "abnormal_sound")
    if abnormal_p >= 0.6:
        abn_trust = 1.0 if has_impact else trust
        w = (24.0 + 20.0 * (abnormal_p - 0.6) / 0.4) * abn_trust * profile.abnormal_weight_scale
        if has_impact and abnormal_p >= 0.75:
            w += 6.0 * profile.abnormal_weight_scale
        score += w
        if w >= 15.0:
            _add_cat(categories, "abnormal_sound")
            reasons.append(f"Jev 声学研判检测到拍桌/撞击/异响（概率 {abnormal_p:.2f}）")

    whisper_thresh = 0.78 if (has_whisper_drop or not (low_clarity and not has_keywords)) else 0.90
    if whisper_p >= whisper_thresh and not near_far_conflict:
        wsp_trust = 1.0 if has_whisper_drop else trust
        w = (
            (20.0 + 15.0 * (whisper_p - whisper_thresh) / max(0.05, 1.0 - whisper_thresh))
            * wsp_trust
            * profile.whisper_weight_scale
        )
        if has_whisper_drop and whisper_p >= 0.85:
            w += 8.0 * profile.whisper_weight_scale
        score += w
        if w >= 14.0:
            _add_cat(categories, "covert")
            reasons.append(f"Jev 声学研判检测到刻意耳语/低声密谋（概率 {whisper_p:.2f}）")

    tamper_p = _noul_prob(jev, "tamper_masking")
    if tamper_p >= 0.6:
        tmp_trust = 1.0 if has_blow else trust
        w = (24.0 + 18.0 * (tamper_p - 0.6) / 0.4) * tmp_trust
        if has_blow and tamper_p >= 0.75:
            w += 6.0
        score += w
        if w >= 15.0:
            _add_cat(categories, "tamper")
            reasons.append(f"Jev 声学研判检测到吹麦/遮挡麦克风干扰（概率 {tamper_p:.2f}）")

    score += _score_emotion_and_scores(jev, emo_entry, emo, emo_conf, trust, categories, reasons)
    return score


def _score_emotion_and_scores(
    jev: dict[str, Any],
    emo_entry: Any,
    emo: str,
    emo_conf: float,
    trust: float,
    categories: list[str],
    reasons: list[str],
) -> float:
    extra = 0.0
    if isinstance(emo_entry, dict):
        if emo in {"angry", "fearful"} and emo_conf >= 0.55:
            extra += 18.0 * trust
            if trust >= 0.8 or emo_conf >= 0.8:
                _add_cat(categories, "emotion")
                reasons.append(f"Jev 情绪识别为高风险情绪 {emo}（置信度 {emo_conf:.2f}）")
        elif emo in {"sad", "anxious"} and emo_conf >= 0.65:
            extra += 10.0 * trust
            if trust >= 0.8:
                _add_cat(categories, "emotion")
                reasons.append(f"Jev 情绪识别为负面情绪 {emo}（置信度 {emo_conf:.2f}）")

    quality_entry = jev.get("audio_quality")
    if isinstance(quality_entry, dict) and quality_entry.get("score") is not None:
        q_score = float(quality_entry["score"])
        if q_score <= 2.0:
            extra += 18.0
            _add_cat(categories, "audio_quality")
            reasons.append(f"Jev 音质完整性评分过低（{q_score:.2f}/5），疑似录音异常或遮挡")

    sev_entry = jev.get("risk_severity")
    if isinstance(sev_entry, dict) and sev_entry.get("score") is not None:
        r_score = float(sev_entry["score"])
        if r_score >= 4.2:
            extra += 42.0
            _add_cat(categories, "jev_risk")
            reasons.append(f"Jev 综合安全风险评分极高（{r_score:.2f}/5）")
        elif r_score >= 3.4:
            extra += 24.0
            _add_cat(categories, "jev_risk")
            reasons.append(f"Jev 综合安全风险评分偏高（{r_score:.2f}/5）")
    return extra


def evaluate_risk(
    *,
    keyword_hits: Optional[list[dict[str, Any]]] = None,
    jev_results: Optional[dict[str, Any]] = None,
    acoustic_features: Optional[dict[str, Any]] = None,
    text: str = "",
    scene: str = "general",
) -> dict[str, Any]:
    """Fuse sensitive keywords, Jev acoustic decisions, and objective acoustic features."""
    hits = list(keyword_hits or [])
    jev = dict(jev_results or {})
    acoustic = dict(acoustic_features or {})

    categories: list[str] = []
    reasons: list[str] = []
    score = _score_keywords(hits, categories, reasons)
    score += _score_jev_signals(jev, acoustic, bool(hits), categories, reasons, scene=scene)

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
