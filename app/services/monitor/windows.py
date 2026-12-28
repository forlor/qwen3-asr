"""Audio loading, prioritized Jev window selection, and multi-window result aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np

MAX_JEV_WINDOWS = 12
WINDOW_SEC = 15.0


def float_audio_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def aggregate_jev_windows(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-window Jev results by taking the highest-risk signal across windows."""
    aggregated: dict[str, Any] = {}
    choice_priorities: dict[str, dict[str, int]] = {
        "emotion_state": {"angry": 4, "fearful": 4, "sad": 3, "anxious": 2, "calm": 1},
        "acoustic_scene": {
            "crying_distress": 5,
            "shouting_conflict": 4,
            "impact_alarm": 4,
            "mic_tamper": 3,
            "whispering": 2,
            "normal_speech": 1,
        },
    }
    for win in windows:
        for key, entry in (win.get("results") or {}).items():
            if not isinstance(entry, dict):
                continue
            if key not in aggregated:
                aggregated[key] = dict(entry)
                continue
            cur, task = aggregated[key], entry.get("task")
            if task == "noul" and float(entry.get("yes_prob") or 0.0) > float(cur.get("yes_prob") or 0.0):
                aggregated[key] = dict(entry)
            elif task == "score":
                better = (
                    float(entry.get("score") or 5.0) < float(cur.get("score") or 5.0)
                    if key == "audio_quality"
                    else float(entry.get("score") or 0.0) > float(cur.get("score") or 0.0)
                )
                if better:
                    aggregated[key] = dict(entry)
            elif task == "choice":
                prio_map = choice_priorities.get(key) or choice_priorities["emotion_state"]
                cur_p = prio_map.get(str(cur.get("label") or "").lower(), 0)
                new_p = prio_map.get(str(entry.get("label") or "").lower(), 0)
                if new_p > cur_p or (
                    new_p == cur_p and float(entry.get("confidence") or 0.0) > float(cur.get("confidence") or 0.0)
                ):
                    aggregated[key] = dict(entry)
    return aggregated


def select_prioritized_windows(
    samples: np.ndarray,
    sample_rate: int,
    *,
    keyword_timestamps: list[float],
    window_sec: float = WINDOW_SEC,
    max_windows: int = MAX_JEV_WINDOWS,
) -> list[tuple[float, float, str]]:
    """Select up to max_windows (start_sec, end_sec, reason) prioritizing keyword hits & loud spikes."""
    duration = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
    if duration <= 0:
        return []
    if duration <= window_sec + 5.0:
        return [(0.0, round(duration, 3), "full_audio")]

    candidates: list[tuple[float, float, float, bool]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + window_sec)
        if end - t < 1.0 and candidates:
            break
        seg = samples[int(t * sample_rate) : int(end * sample_rate)]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        has_kw = any(t - 1.0 <= ts <= end + 1.0 for ts in keyword_timestamps)
        candidates.append((round(t, 3), round(end, 3), rms, has_kw))
        t += window_sec

    if len(candidates) <= max_windows:
        return [(s, e, "keyword_hit" if kw else "coverage") for s, e, _, kw in candidates]

    selected: dict[int, str] = {}
    for idx, (_, _, _, has_kw) in enumerate(candidates):
        if has_kw and len(selected) < max_windows:
            selected[idx] = "keyword_hit"
    for idx in sorted(range(len(candidates)), key=lambda i: candidates[i][2], reverse=True):
        if len(selected) >= max_windows - 2:
            break
        selected.setdefault(idx, "loudness_peak")
    remaining = max_windows - len(selected)
    if remaining > 0:
        step = max(1, len(candidates) // remaining)
        for idx in range(0, len(candidates), step):
            if len(selected) >= max_windows:
                break
            selected.setdefault(idx, "coverage")
    return [(candidates[i][0], candidates[i][1], selected[i]) for i in sorted(selected)]


def load_audio_mono_16k(audio_path: str) -> tuple[np.ndarray, int]:
    """Fast path via soundfile for already-normalized 16kHz mono WAV, fallback to librosa."""
    import soundfile as sf

    try:
        info = sf.info(audio_path)
        if info.format == "WAV" and info.samplerate == 16000 and info.channels == 1:
            data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)
    except Exception:
        pass
    try:
        from app.utils.audio_processor import AudioProcessor

        audio_np, sr = AudioProcessor.load_audio_from_file(audio_path, target_sr=16000)
        return np.asarray(audio_np, dtype=np.float32), int(sr)
    except Exception:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=-1)
        return np.asarray(data, dtype=np.float32), int(sr)
