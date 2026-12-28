"""Fast/slow dual-channel acoustic probability smoother for realtime Jev windows.

- Fast path (0 extra latency): passes acute/corroborated hazards immediately on window 1
  (keyword hit, loud shouting with angry/fearful emotion, high-prob screaming, or sharp impact).
- Slow path (anti-jitter): damps isolated single-window noul spikes from normal emphasis,
  coughs, or narrowband distortion while confirming sustained behavior on consecutive windows.
"""

from __future__ import annotations

from typing import Any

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


def _is_fast_path(
    key: str,
    raw_p: float,
    *,
    has_keywords: bool,
    is_loud: bool,
    peak_db: float,
    emo: str,
) -> bool:
    if has_keywords:
        return True
    if key == "distress_cry" and raw_p >= 0.85:
        return True
    if key == "abnormal_sound" and raw_p >= 0.85 and peak_db >= -3.0:
        return True
    if (
        key in {"conflict_shout", "verbal_aggression"}
        and raw_p >= 0.90
        and is_loud
        and emo in {"angry", "fearful"}
    ):
        return True
    return False


class RealtimeAcousticSmoother:
    """Stateful dual-channel EMA + consecutive-window confirmation per WS session."""

    def __init__(self, alpha: float = 0.60, baseline_prior: float = 0.12) -> None:
        self._alpha = alpha
        self._prior = baseline_prior
        self._ema: dict[str, float] = {}
        self._consec: dict[str, int] = {}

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
        is_loud = rms_db >= -15.0 and peak_db >= -2.0
        emo_entry = raw_jev.get("emotion_state")
        emo = str(emo_entry.get("label") or "").lower() if isinstance(emo_entry, dict) else ""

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
            prev = self._ema.get(key, self._prior)
            ema = round(self._alpha * raw_p + (1.0 - self._alpha) * prev, 4)
            self._ema[key] = ema

            consec = (self._consec.get(key, 0) + 1) if raw_p >= 0.60 else 0
            self._consec[key] = consec

            fast = _is_fast_path(
                key,
                raw_p,
                has_keywords=has_keywords,
                is_loud=is_loud,
                peak_db=peak_db,
                emo=emo,
            )
            if fast:
                eff = round(raw_p, 4)
            elif consec >= 2:
                eff = round(max(ema, raw_p * 0.92), 4)
            else:
                # Single uncorroborated window spike cannot breach 0.60 threshold alone
                eff = round(min(ema, 0.56), 4)

            item["yes_prob"] = eff
            item["no_prob"] = round(max(0.0, min(1.0, 1.0 - eff)), 4)
            item["label"] = "yes" if eff >= 0.5 else "no"
            item["confidence"] = max(item["yes_prob"], item["no_prob"])
            item["raw_yes_prob"] = round(raw_p, 4)
            item["smoothed_yes_prob"] = ema
            item["fast_path"] = fast
            item["consecutive_windows"] = consec
            smoothed[key] = item

        return smoothed
