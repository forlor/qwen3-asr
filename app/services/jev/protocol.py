"""Official QwenAudio/Qwen-Audio-Jev v0.6.4 request builder and response normalizer."""

from __future__ import annotations

import re
from typing import Any, Optional

from .presets import JevTaskSpec

_SCORE_PREFIX_RE = re.compile(r"^\s*\d+\s*[:=.\-]\s*")


def _coerce_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if num == num else None
    except (TypeError, ValueError):
        return None


def _extract_primary_answer(raw: Any) -> Any:
    if isinstance(raw, dict):
        answers = raw.get("answers")
        if isinstance(answers, dict) and answers:
            return answers["q1"] if "q1" in answers else next(iter(answers.values()))
    return raw


def _coerce_score_criteria(spec: JevTaskSpec, score_values: list[int]) -> list[str]:
    """Ensure score criteria is an ordered list[str] matching len(score_values) per official protocol."""
    expected = len(score_values)
    raw = spec.criteria
    levels: list[str] = []
    if isinstance(raw, list):
        levels = [str(item).strip() for item in raw if str(item).strip()]
    elif isinstance(raw, dict):
        levels = [str(v or k).strip() for k, v in raw.items() if str(v or k).strip()]
    elif isinstance(raw, str) and raw.strip():
        parts = [p.strip() for p in re.split(r"[;\n]+", raw.strip()) if p.strip()]
        levels = [_SCORE_PREFIX_RE.sub("", p).strip() or p for p in parts]

    if len(levels) == expected and len(set(levels)) == expected:
        return levels
    return [f"Level {val}" for val in score_values]


def _coerce_choice_criteria(spec: JevTaskSpec) -> dict[str, Optional[str]]:
    """Build official choice criteria dict (2..64 distinct keys)."""
    if isinstance(spec.criteria, dict) and len(spec.criteria) >= 2:
        return {
            str(k).strip(): (str(v).strip() if v is not None and str(v).strip() else None)
            for k, v in spec.criteria.items()
            if str(k).strip()
        }
    if isinstance(spec.criteria, list) and len(spec.criteria) >= 2:
        return {str(k).strip(): None for k in spec.criteria if str(k).strip()}
    choices = [str(c).strip() for c in (spec.choices or []) if str(c).strip()]
    if len(choices) < 2:
        raise ValueError(f"Choice task {spec.id!r} requires at least 2 distinct options")
    return {name: None for name in choices}


def _build_official_request(spec: JevTaskSpec, audio_path: Optional[str] = None) -> dict[str, Any]:
    """Translate JevTaskSpec into an official QwenAudio/Qwen-Audio-Jev v0.6.4 request dict."""
    req: dict[str, Any] = {
        "task": spec.task,
        "question": spec.question.strip(),
        "question_id": spec.id,
    }
    if audio_path:
        req["audio"] = [audio_path]
    if spec.task == "noul":
        req["criteria"] = [0, 1]
    elif spec.task == "choice":
        req["criteria"] = _coerce_choice_criteria(spec)
    else:
        score_values = sorted(set(int(v) for v in (spec.score_values or [1, 2, 3, 4, 5])))
        if len(score_values) < 2 or len(score_values) > 10:
            score_values = [1, 2, 3, 4, 5]
        req["criteria"] = _coerce_score_criteria(spec, score_values)
        req["score_values"] = score_values
    return req


def _normalize_noul(spec: JevTaskSpec, payload: Any) -> dict[str, Any]:
    label = "uncertain"
    yes_prob: Optional[float] = None
    no_prob: Optional[float] = None
    confidence: Optional[float] = None

    if isinstance(payload, dict):
        noul_val = _coerce_float(payload.get("noul"))
        if noul_val is not None:
            yes_prob = max(0.0, min(1.0, noul_val))
            no_prob = 1.0 - yes_prob
            label = "yes" if yes_prob >= 0.5 else "no"
            confidence = max(yes_prob, no_prob)
        else:
            raw_label = str(
                payload.get("label") or payload.get("answer") or payload.get("prediction") or ""
            ).strip().lower()
            probs = payload.get("probs") or payload.get("probabilities") or {}
            if isinstance(probs, dict):
                for k, v in probs.items():
                    kl, fv = str(k).strip().lower(), _coerce_float(v)
                    if fv is None:
                        continue
                    if kl in {"yes", "true", "1", "positive"}:
                        yes_prob = fv
                    elif kl in {"no", "false", "0", "negative"}:
                        no_prob = fv
            if yes_prob is None:
                yes_prob = _coerce_float(payload.get("yes_prob", payload.get("prob_yes")))
            if no_prob is None:
                no_prob = _coerce_float(payload.get("no_prob", payload.get("prob_no")))
            confidence = _coerce_float(payload.get("confidence", payload.get("score")))
            if raw_label in {"yes", "true", "1", "positive"}:
                label = "yes"
            elif raw_label in {"no", "false", "0", "negative"}:
                label = "no"
            elif yes_prob is not None:
                label = "yes" if yes_prob >= 0.5 else "no"
    elif isinstance(payload, bool):
        label, yes_prob, no_prob = ("yes", 1.0, 0.0) if payload else ("no", 0.0, 1.0)
    elif isinstance(payload, (int, float)):
        yes_prob = max(0.0, min(1.0, float(payload)))
        no_prob = 1.0 - yes_prob
        label = "yes" if yes_prob >= 0.5 else "no"

    if yes_prob is None and no_prob is not None:
        yes_prob = max(0.0, min(1.0, 1.0 - no_prob))
    if yes_prob is None:
        yes_prob = 0.85 if label == "yes" else (0.15 if label == "no" else 0.5)
    no_prob = max(0.0, min(1.0, 1.0 - yes_prob)) if no_prob is None else no_prob
    confidence = max(yes_prob, no_prob) if confidence is None else confidence
    return {
        "id": spec.id,
        "task": spec.task,
        "category": spec.category,
        "label": label,
        "yes_prob": round(float(yes_prob), 4),
        "no_prob": round(float(no_prob), 4),
        "confidence": round(float(confidence), 4),
    }


def _normalize_choice(spec: JevTaskSpec, payload: Any) -> dict[str, Any]:
    choices = list(spec.choices or [])
    if not choices and isinstance(spec.criteria, dict):
        choices = list(spec.criteria.keys())
    elif not choices and isinstance(spec.criteria, list):
        choices = [str(c) for c in spec.criteria]

    label = ""
    probabilities: dict[str, float] = {}
    confidence = 0.0
    if isinstance(payload, dict):
        label = str(
            payload.get("choice")
            or payload.get("label")
            or payload.get("answer")
            or payload.get("prediction")
            or ""
        ).strip()
        probs = payload.get("probabilities") or payload.get("probs") or {}
        if isinstance(probs, dict):
            for k, v in probs.items():
                fv = _coerce_float(v)
                if fv is not None:
                    probabilities[str(k)] = round(fv, 4)
        conf = _coerce_float(payload.get("confidence", payload.get("score")))
        if conf is not None:
            confidence = conf
    elif isinstance(payload, str):
        label = payload.strip()

    if not label and probabilities:
        label = max(probabilities.items(), key=lambda item: item[1])[0]
    if choices and label:
        low_map = {c.lower(): c for c in choices}
        label = low_map.get(label.lower(), label)
    if confidence <= 0.0:
        confidence = probabilities.get(label) or (
            max(probabilities.values()) if probabilities else (0.8 if label else 0.0)
        )

    return {
        "id": spec.id,
        "task": spec.task,
        "category": spec.category,
        "label": label or (choices[0] if choices else "unknown"),
        "probabilities": probabilities,
        "confidence": round(float(confidence), 4),
    }


def _normalize_score(spec: JevTaskSpec, payload: Any) -> dict[str, Any]:
    score_values = list(spec.score_values or [1, 2, 3, 4, 5])
    score_val: Optional[float] = None
    probabilities: dict[str, float] = {}
    confidence = 0.0

    if isinstance(payload, dict):
        if payload.get("mapped_score") is not None:
            score_val = _coerce_float(payload.get("mapped_score"))
        if score_val is None:
            raw_s = payload.get("score")
            score_val = _coerce_float(
                raw_s
                if raw_s is not None
                else payload.get("expected_score", payload.get("answer", payload.get("value")))
            )
        probs = payload.get("probabilities") or payload.get("probs") or {}
        if isinstance(probs, dict):
            for k, v in probs.items():
                fv = _coerce_float(v)
                if fv is not None:
                    probabilities[str(k)] = round(fv, 4)
        conf = _coerce_float(payload.get("confidence"))
        if conf is not None:
            confidence = conf
    else:
        score_val = _coerce_float(payload)

    if score_val is None and probabilities:
        weighted, total_p = 0.0, 0.0
        for k, v in probabilities.items():
            kn = _coerce_float(k)
            if kn is not None:
                weighted += kn * v
                total_p += v
        if total_p > 0:
            score_val = weighted / total_p
    if score_val is None:
        score_val = float(score_values[len(score_values) // 2])
    if confidence <= 0.0:
        confidence = max(probabilities.values()) if probabilities else 0.8

    return {
        "id": spec.id,
        "task": spec.task,
        "category": spec.category,
        "score": round(float(score_val), 3),
        "scale": [min(score_values), max(score_values)],
        "probabilities": probabilities,
        "confidence": round(float(confidence), 4),
    }


def _normalize_jev_output(spec: JevTaskSpec, raw: Any) -> dict[str, Any]:
    """Normalize Qwen-Audio-Jev v0.6.4 output into a stable response schema."""
    payload = _extract_primary_answer(raw)
    if spec.task == "noul":
        return _normalize_noul(spec, payload)
    if spec.task == "choice":
        return _normalize_choice(spec, payload)
    return _normalize_score(spec, payload)
