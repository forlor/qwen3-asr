"""Zero-VRAM objective acoustic and dialogue behavioral feature extraction."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

_CLEAN_TEXT_RE = re.compile(r"[\s，。！？、；：,.!?;:\-\(\)\[\]\"'“”‘’]+")


def _load_float32_mono(
    audio: Union[np.ndarray, bytes, bytearray, str, Path],
    sample_rate: int = 16000,
) -> tuple[np.ndarray, int]:
    if isinstance(audio, (bytes, bytearray)):
        if len(audio) < 2:
            return np.zeros(0, dtype=np.float32), sample_rate
        usable = len(audio) - (len(audio) % 2)
        arr = np.frombuffer(audio[:usable], dtype="<i2").astype(np.float32) / 32768.0
        return arr, sample_rate

    if isinstance(audio, np.ndarray):
        arr = np.asarray(audio)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float32) / 32768.0
        else:
            arr = arr.astype(np.float32)
        return np.clip(arr, -1.0, 1.0), sample_rate

    # File path
    import soundfile as sf

    data, sr = sf.read(str(audio), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=-1)
    return np.clip(data.astype(np.float32), -1.0, 1.0), int(sr)


def extract_acoustic_features(
    audio: Union[np.ndarray, bytes, bytearray, str, Path],
    sample_rate: int = 16000,
    *,
    text: str = "",
    segments: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Extract objective loudness, clipping, silence, speech rate, and dialogue turn metrics."""
    samples, sr = _load_float32_mono(audio, sample_rate=sample_rate)
    if samples.size == 0 or sr <= 0:
        return {
            "duration_sec": 0.0,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "loudness_spike_db": 0.0,
            "clipping_ratio": 0.0,
            "silence_ratio": 1.0,
            "max_silence_sec": 0.0,
            "speech_rate_cps": 0.0,
            "speaker_overlap_ratio": 0.0,
            "turn_switch_rate_per_min": 0.0,
            "anomalies": ["mic_muted_or_dead"],
        }

    duration_sec = float(samples.size) / float(sr)
    abs_samples = np.abs(samples)
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(abs_samples))
    rms_db = 20.0 * math.log10(max(rms, 1e-5))
    peak_db = 20.0 * math.log10(max(peak, 1e-5))
    clipping_ratio = float(np.mean(abs_samples >= 0.98))

    # 50ms frame energy analysis
    frame_len = max(1, int(sr * 0.05))
    num_frames = max(1, samples.size // frame_len)
    trimmed = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))

    silence_threshold_db = -45.0
    silent_mask = frame_db < silence_threshold_db
    silence_ratio = float(np.mean(silent_mask))

    # Longest contiguous silence span
    max_silent_frames = 0
    cur_silent = 0
    for is_silent in silent_mask:
        if is_silent:
            cur_silent += 1
            if cur_silent > max_silent_frames:
                max_silent_frames = cur_silent
        else:
            cur_silent = 0
    max_silence_sec = float(max_silent_frames) * (float(frame_len) / float(sr))

    # Loudness spike: difference between high percentile (or max) and median active speech loudness
    active_db = frame_db[~silent_mask]
    if active_db.size >= 4:
        baseline_db = float(np.median(active_db))
        spike_db = float(np.percentile(active_db, 98)) - baseline_db
    elif active_db.size > 0:
        baseline_db = float(np.median(frame_db))
        spike_db = float(np.max(active_db)) - baseline_db
    else:
        spike_db = 0.0
    loudness_spike_db = max(0.0, spike_db)

    # Speech rate (characters per active second)
    cleaned_text = _CLEAN_TEXT_RE.sub("", text or "")
    active_sec = max(0.25, duration_sec * (1.0 - silence_ratio))
    speech_rate_cps = float(len(cleaned_text)) / active_sec if cleaned_text else 0.0

    # Dialogue turn switching & speaker overlap from ASR diarization segments
    speaker_overlap_ratio = 0.0
    turn_switch_rate_per_min = 0.0
    if segments and len(segments) >= 2 and duration_sec > 0:
        ordered = sorted(
            [
                s
                for s in segments
                if s.get("start") is not None and s.get("end") is not None
            ],
            key=lambda s: (float(s["start"]), float(s["end"])),
        )
        overlap_sec = 0.0
        turn_switches = 0
        prev_speaker = None
        prev_end = 0.0
        for seg in ordered:
            start_t = float(seg["start"])
            end_t = float(seg["end"])
            spk = str(seg.get("speaker") or "")
            if prev_speaker is not None and spk and spk != prev_speaker:
                turn_switches += 1
                if start_t < prev_end:
                    overlap_sec += min(prev_end, end_t) - start_t
            if spk:
                prev_speaker = spk
            prev_end = max(prev_end, end_t)
        speaker_overlap_ratio = min(1.0, max(0.0, overlap_sec / duration_sec))
        turn_switch_rate_per_min = float(turn_switches) / max(duration_sec / 60.0, 0.1)

    anomalies: list[str] = []
    if duration_sec >= 1.5 and (rms_db < -55.0 or silence_ratio >= 0.98):
        anomalies.append("mic_muted_or_dead")
    elif duration_sec >= 5.0 and max_silence_sec >= 8.0:
        anomalies.append("prolonged_silence")
    if loudness_spike_db >= 14.0 and peak_db >= -10.0:
        anomalies.append("sudden_loud_spike")
    if clipping_ratio >= 0.01:
        anomalies.append("audio_clipping")
    if speech_rate_cps >= 8.5 and len(cleaned_text) >= 12:
        anomalies.append("abnormally_fast_speech")
    if speaker_overlap_ratio >= 0.12:
        anomalies.append("heavy_speaker_overlap")
    if turn_switch_rate_per_min >= 24.0 and len(segments or []) >= 6:
        anomalies.append("frequent_interruption")

    return {
        "duration_sec": round(duration_sec, 3),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "loudness_spike_db": round(loudness_spike_db, 2),
        "clipping_ratio": round(clipping_ratio, 5),
        "silence_ratio": round(silence_ratio, 4),
        "max_silence_sec": round(max_silence_sec, 2),
        "speech_rate_cps": round(speech_rate_cps, 2),
        "speaker_overlap_ratio": round(speaker_overlap_ratio, 4),
        "turn_switch_rate_per_min": round(turn_switch_rate_per_min, 2),
        "anomalies": anomalies,
    }
