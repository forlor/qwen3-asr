"""Speech-aware AGC and soft-probability speaker recovery for Nemotron diarization."""

from __future__ import annotations

import numpy as np


def level_audio_for_diarization(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    target_rms: float = 0.09,
    max_gain: float = 4.0,
    min_speech_rms: float = 0.0035,
    max_boost_rms: float = 0.055,
) -> np.ndarray:
    """Boost only genuinely quiet speech frames toward target_rms without distorting normal speech."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or sample_rate <= 0:
        return arr
    if float(np.max(np.abs(arr))) < min_speech_rms:
        return arr

    frame_len = max(1, int(sample_rate // 10))  # 100ms frames
    num_frames = max(1, (arr.size + frame_len - 1) // frame_len)
    padded_len = num_frames * frame_len
    if padded_len == arr.size:
        frames = arr.reshape(num_frames, frame_len)
    else:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: arr.size] = arr
        frames = padded.reshape(num_frames, frame_len)

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    frame_peak = np.max(np.abs(frames), axis=1)
    p15 = float(np.percentile(frame_rms, 15))
    p90 = float(np.percentile(frame_rms, 90))
    if p90 > p15 * 1.35:
        speech_gate = max(min_speech_rms, min(p15 * 1.25, p90 * 0.45))
    else:
        speech_gate = min_speech_rms

    quiet_speech = (frame_rms >= speech_gate) & (frame_rms < max_boost_rms)
    peak_safe_cap = np.maximum(1.0, 0.78 / np.maximum(frame_peak, 1e-4))
    desired_gain = np.clip(target_rms / np.maximum(frame_rms, 1e-4), 1.0, max_gain)
    raw_gains = np.where(quiet_speech, np.minimum(desired_gain, peak_safe_cap), 1.0).astype(np.float32)

    if num_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        gains = np.convolve(np.pad(raw_gains, (1, 1), mode="edge"), kernel, mode="valid")
    else:
        gains = raw_gains

    sample_gains = np.repeat(gains, frame_len)[: arr.size]
    leveled = arr * sample_gains
    # Soft-knee limiter above 0.85 preserves sign strictly and avoids hard digital clipping
    abs_val = np.abs(leveled)
    over = abs_val > 0.85
    if np.any(over):
        limited = 0.85 + 0.13 * np.tanh((abs_val[over] - 0.85) / 0.13)
        leveled = leveled.copy()
        leveled[over] = np.sign(leveled[over]) * limited
    return np.clip(leveled, -0.98, 0.98).astype(np.float32, copy=False)


def supplement_soft_speaker_segments(
    raw_segments: list[dict[str, float | int]],
    probabilities: np.ndarray,
    frame_seconds: float,
    duration: float,
    *,
    min_prob: float = 0.24,
    min_margin: float = 0.10,
    min_duration_sec: float = 0.28,
    max_gap_sec: float = 0.15,
) -> list[dict[str, float | int]]:
    """Recover distinct quiet-speaker turns in [min_prob, 0.50) missed by hard 0.5 thresholding."""
    total_frames = int(probabilities.shape[0]) if probabilities.ndim == 2 else 0
    if total_frames == 0 or frame_seconds <= 0 or probabilities.shape[1] < 2:
        return list(raw_segments)

    covered = np.zeros(total_frames, dtype=bool)
    for seg in raw_segments:
        s_idx = max(0, int(round(float(seg["Start"]) / frame_seconds)))
        e_idx = min(total_frames, int(round(float(seg["End"]) / frame_seconds)))
        if e_idx > s_idx:
            covered[s_idx:e_idx] = True

    top1_col = np.argmax(probabilities, axis=1)
    top1_p = probabilities[np.arange(total_frames), top1_col]
    top2_p = np.partition(probabilities, -2, axis=1)[:, -2]
    valid = (~covered) & (top1_p >= min_prob) & ((top1_p - top2_p) >= min_margin)
    # Only recover established speakers once at least one speaker has crossed 0.50,
    # preventing weak background noise from minting a phantom 说话人3.
    established = {int(seg["Speaker"]) for seg in raw_segments}
    if established:
        valid &= np.isin(top1_col, list(established))
    if not np.any(valid):
        return list(raw_segments)

    # Extract raw runs per frame, then bridge tiny gaps (<= max_gap_sec) for same speaker
    min_frames = max(1, int(round(min_duration_sec / frame_seconds)))
    max_gap_frames = max(0, int(round(max_gap_sec / frame_seconds)))

    runs: list[list[int]] = []
    idx = 0
    while idx < total_frames:
        if not valid[idx]:
            idx += 1
            continue
        col = int(top1_col[idx])
        start = idx
        while idx < total_frames and valid[idx] and int(top1_col[idx]) == col:
            idx += 1
        end = idx
        if (
            runs
            and runs[-1][2] == col
            and (start - runs[-1][1]) <= max_gap_frames
            and not np.any(covered[runs[-1][1] : start])
        ):
            runs[-1][1] = end
        else:
            runs.append([start, end, col])

    out = list(raw_segments)
    for start, end, col in runs:
        if (end - start) < min_frames:
            continue
        start_sec = round(start * frame_seconds, 4)
        end_sec = round(min(duration, end * frame_seconds), 4)
        if end_sec > start_sec:
            out.append({"Start": start_sec, "End": end_sec, "Speaker": col})
    return out
