"""Fast/slow dual-channel acoustic probability smoother for realtime Jev windows.

- Fast path (0 extra latency): passes acute/corroborated hazards immediately on window 1
  (keyword hit, loud shouting with angry/fearful emotion, high-prob screaming, or sharp impact).
- Slow path (anti-jitter): damps isolated single-window noul spikes from normal emphasis,
  coughs, or narrowband distortion while confirming sustained behavior on consecutive windows.
"""

from __future__ import annotations

from collections import deque
from statistics import median
from typing import Any, Optional

_NOUL_KEYS = frozenset(
    {
        "conflict_shout",
        "distress_cry",
        "verbal_aggression",
        "abnormal_sound",
        "whisper_covert",
        "tamper_masking",
    }
)


def _calibrate_raw_prob(
    key: str,
    raw_p: float,
    *,
    acoustic: dict[str, Any],
    has_keywords: bool,
    emo: str,
    peak_db: float,
    steady_norm_vol: bool,
    relative_whisper_drop: bool,
    audio_quality_score: Optional[float],
) -> float:
    """Apply zero-VRAM per-dimension physical cross-calibration to reduce narrowband/distance drift."""
    if has_keywords:
        return raw_p
    if key in {"conflict_shout", "verbal_aggression"} and steady_norm_vol and emo == "calm":
        return raw_p * 0.60
    if key == "whisper_covert":
        if relative_whisper_drop:
            return raw_p
        if steady_norm_vol:
            return raw_p * 0.55
    if (
        key == "abnormal_sound"
        and "transient_impact_detected" in acoustic
        and not acoustic["transient_impact_detected"]
        and peak_db < -6.0
    ):
        return raw_p * 0.60
    if (
        key == "tamper_masking"
        and "lf_rumble_ratio" in acoustic
        and float(acoustic["lf_rumble_ratio"]) < 0.25
        and float(acoustic.get("clipping_ratio") or 0.0) < 0.005
        and (audio_quality_score is None or audio_quality_score > 2.5)
    ):
        return raw_p * 0.65
    return raw_p


def _is_fast_path(
    key: str,
    cal_p: float,
    *,
    has_keywords: bool,
    is_loud: bool,
    peak_db: float,
    emo: str,
    transient_impact: bool,
    mic_blow: bool,
    relative_whisper_drop: bool,
    silence_ratio: float,
) -> bool:
    if has_keywords:
        return True
    if key == "distress_cry" and cal_p >= 0.85:
        return True
    if key == "abnormal_sound" and (
        (transient_impact and cal_p >= 0.78) or (cal_p >= 0.85 and peak_db >= -3.0)
    ):
        return True
    if key == "tamper_masking" and mic_blow and cal_p >= 0.75:
        return True
    if key == "whisper_covert" and relative_whisper_drop and cal_p >= 0.88 and silence_ratio < 0.75:
        return True
    if (
        key in {"conflict_shout", "verbal_aggression"}
        and cal_p >= 0.90
        and is_loud
        and emo in {"angry", "fearful"}
    ):
        return True
    return False


class RealtimeAcousticSmoother:
    """Stateful dual-channel EMA + per-session adaptive loudness baseline + consecutive confirmation."""

    def __init__(self, alpha: float = 0.60, baseline_prior: float = 0.12) -> None:
        self._alpha = alpha
        self._prior = baseline_prior
        self._ema: dict[str, float] = {}
        self._consec: dict[str, int] = {}
        self._baseline_rms_samples: deque[float] = deque(maxlen=15)
        self._min_baseline_samples: int = 3

    def apply(
        self,
        raw_jev: dict[str, Any],
        *,
        acoustic: dict[str, Any],
        has_keywords: bool,
    ) -> dict[str, Any]:
        if not raw_jev:
            return {}

        rms_db = float(acoustic.get("rms_db") if acoustic.get("rms_db") is not None else -60.0)
        peak_db = float(acoustic.get("peak_db") if acoustic.get("peak_db") is not None else -60.0)
        silence_ratio = float(
            acoustic.get("silence_ratio") if acoustic.get("silence_ratio") is not None else 0.0
        )
        transient_impact = bool(acoustic.get("transient_impact_detected", False))
        mic_blow = bool(acoustic.get("mic_blow_detected", False))

        baseline_ready = len(self._baseline_rms_samples) >= self._min_baseline_samples
        baseline_rms_db = (
            round(float(median(self._baseline_rms_samples)), 2) if baseline_ready else None
        )
        delta_rms_db = round(rms_db - baseline_rms_db, 2) if baseline_rms_db is not None else None
        if baseline_rms_db is not None:
            acoustic["session_baseline_rms_db"] = baseline_rms_db
            acoustic["relative_rms_delta_db"] = delta_rms_db

        relative_loud_surge = bool(
            baseline_ready
            and delta_rms_db is not None
            and delta_rms_db >= 5.5
            and rms_db >= -20.0
            and peak_db >= -3.5
        )
        is_loud = bool(
            (not baseline_ready and rms_db >= -15.0 and peak_db >= -2.0)
            or relative_loud_surge
            or (rms_db >= -10.0 and peak_db >= -1.0)
        )
        relative_whisper_drop = bool(
            baseline_ready
            and delta_rms_db is not None
            and delta_rms_db <= -7.0
            and rms_db <= -24.0
        )
        steady_norm_vol = bool(
            baseline_ready and delta_rms_db is not None and abs(delta_rms_db) <= 2.5
        )

        emo_entry = raw_jev.get("emotion_state")
        emo = str(emo_entry.get("label") or "").lower() if isinstance(emo_entry, dict) else ""
        qual_entry = raw_jev.get("audio_quality")
        audio_quality_score = (
            float(qual_entry["score"])
            if isinstance(qual_entry, dict) and qual_entry.get("score") is not None
            else None
        )

        smoothed: dict[str, Any] = {}
        for key, entry in raw_jev.items():
            if not isinstance(entry, dict):
                smoothed[key] = entry
                continue
            item = dict(entry)
            if key not in _NOUL_KEYS or item.get("task") != "noul":
                smoothed[key] = item
                continue

            raw_p = float(item.get("yes_prob") or 0.0)
            cal_p = _calibrate_raw_prob(
                key,
                raw_p,
                acoustic=acoustic,
                has_keywords=has_keywords,
                emo=emo,
                peak_db=peak_db,
                steady_norm_vol=steady_norm_vol,
                relative_whisper_drop=relative_whisper_drop,
                audio_quality_score=audio_quality_score,
            )
            prev = self._ema.get(key, self._prior)
            ema = round(self._alpha * cal_p + (1.0 - self._alpha) * prev, 4)
            self._ema[key] = ema

            consec = (self._consec.get(key, 0) + 1) if cal_p >= 0.60 else 0
            self._consec[key] = consec

            fast = _is_fast_path(
                key,
                cal_p,
                has_keywords=has_keywords,
                is_loud=is_loud,
                peak_db=peak_db,
                emo=emo,
                transient_impact=transient_impact,
                mic_blow=mic_blow,
                relative_whisper_drop=relative_whisper_drop,
                silence_ratio=silence_ratio,
            )
            if fast:
                eff = round(cal_p, 4)
            elif consec >= 2:
                eff = round(max(ema, cal_p * 0.92), 4)
            else:
                eff = round(min(ema, 0.56), 4)

            item["yes_prob"] = eff
            item["no_prob"] = round(max(0.0, min(1.0, 1.0 - eff)), 4)
            item["label"] = "yes" if eff >= 0.5 else "no"
            item["confidence"] = max(item["yes_prob"], item["no_prob"])
            item["raw_yes_prob"] = round(raw_p, 4)
            item["calibrated_yes_prob"] = round(cal_p, 4)
            item["smoothed_yes_prob"] = ema
            item["fast_path"] = fast
            item["consecutive_windows"] = consec
            smoothed[key] = item

        if (
            rms_db > -45.0
            and silence_ratio < 0.75
            and not (is_loud and emo in {"angry", "fearful"})
            and not transient_impact
            and not mic_blow
        ):
            self._baseline_rms_samples.append(rms_db)

        return smoothed
