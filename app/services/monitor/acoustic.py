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
        arr = arr.astype(np.float32) / 32768.0 if np.issubdtype(arr.dtype, np.integer) else arr.astype(np.float32)
        return np.clip(arr, -1.0, 1.0), sample_rate

    import soundfile as sf

    data, sr = sf.read(str(audio), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=-1)
    return np.clip(data.astype(np.float32), -1.0, 1.0), int(sr)


def _compute_spectral_ratios(samples: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (hf_energy_ratio >=3.4kHz, lf_rumble_ratio 20..150Hz) in a single FFT pass."""
    if sr <= 0 or samples.size < 512:
        return 0.0, 0.0
    fft_slice = samples[: min(samples.size, sr * 8)]
    fft_slice = fft_slice - float(np.mean(fft_slice))
    power = np.abs(np.fft.rfft(fft_slice)) ** 2
    freqs = np.fft.rfftfreq(fft_slice.size, d=1.0 / float(sr))
    total_power = float(np.sum(power))
    if total_power <= 1e-12:
        return 0.0, 0.0
    hf = float(np.sum(power[freqs >= 3400.0]) / total_power) if sr >= 8000 else 0.0
    lf = float(np.sum(power[(freqs >= 20.0) & (freqs < 150.0)]) / total_power)
    return hf, lf


def _analyze_transient_impact(
    samples: np.ndarray, sr: int, rms_db: float, peak_db: float
) -> tuple[float, float, bool]:
    """Detect sharp percussive impacts (table slams/banging) while ignoring silence-to-speech onset."""
    crest_db = max(0.0, peak_db - rms_db)
    frame_len = max(1, int(sr * 0.02))
    num_frames = samples.size // frame_len
    if num_frames < 2:
        return crest_db, 0.0, False
    trimmed = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    frame20_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))
    # Floor frames at -35 dB so silence (-100 dB) -> speech onset (-20 dB) never triggers false impacts
    floored = np.maximum(frame20_db, -35.0)
    transient_attack_db = max(0.0, float(np.max(np.diff(floored))))
    transient_impact_detected = bool(
        peak_db >= -6.0 and transient_attack_db >= 14.0 and crest_db >= 15.5
    )
    return crest_db, transient_attack_db, transient_impact_detected


def _analyze_frame_energy(samples: np.ndarray, sr: int, rms_db: float) -> dict[str, float]:
    frame_len = max(1, int(sr * 0.05))
    num_frames = max(1, samples.size // frame_len)
    trimmed = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))

    silent_mask = frame_db < -45.0
    silence_ratio = float(np.mean(silent_mask))

    max_silent = 0
    cur_silent = 0
    for is_silent in silent_mask:
        if is_silent:
            cur_silent += 1
            if cur_silent > max_silent:
                max_silent = cur_silent
        else:
            cur_silent = 0
    max_silence_sec = float(max_silent) * (float(frame_len) / float(sr))

    noise_floor_db = float(np.percentile(frame_db, 15))
    estimated_snr_db = max(0.0, float(np.percentile(frame_db, 90)) - noise_floor_db)

    active_db = frame_db[~silent_mask]
    if active_db.size >= 4:
        p98_db = float(np.percentile(active_db, 98))
        spike_db = p98_db - float(np.median(active_db))
    elif active_db.size > 0:
        p98_db = float(np.max(active_db))
        spike_db = p98_db - float(np.median(frame_db))
    else:
        p98_db = rms_db
        spike_db = 0.0

    return {
        "silence_ratio": silence_ratio,
        "max_silence_sec": max_silence_sec,
        "noise_floor_db": noise_floor_db,
        "estimated_snr_db": estimated_snr_db,
        "p98_db": p98_db,
        "loudness_spike_db": max(0.0, spike_db),
    }


def _analyze_dialogue_turns(
    segments: Optional[list[dict[str, Any]]], duration_sec: float
) -> tuple[float, float]:
    if not segments or len(segments) < 2 or duration_sec <= 0:
        return 0.0, 0.0
    ordered = sorted(
        [s for s in segments if s.get("start") is not None and s.get("end") is not None],
        key=lambda s: (float(s["start"]), float(s["end"])),
    )
    overlap_sec = 0.0
    turn_switches = 0
    prev_speaker = None
    prev_end = 0.0
    for seg in ordered:
        start_t, end_t = float(seg["start"]), float(seg["end"])
        spk = str(seg.get("speaker") or "")
        if prev_speaker is not None and spk and spk != prev_speaker:
            turn_switches += 1
            if start_t < prev_end:
                overlap_sec += min(prev_end, end_t) - start_t
        if spk:
            prev_speaker = spk
        prev_end = max(prev_end, end_t)
    overlap_ratio = min(1.0, max(0.0, overlap_sec / duration_sec))
    switch_rate = float(turn_switches) / max(duration_sec / 60.0, 0.1)
    return overlap_ratio, switch_rate


def extract_acoustic_features(
    audio: Union[np.ndarray, bytes, bytearray, str, Path],
    sample_rate: int = 16000,
    *,
    text: str = "",
    segments: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Extract objective loudness, clarity/SNR, clipping, silence, speech rate, and turn metrics."""
    samples, sr = _load_float32_mono(audio, sample_rate=sample_rate)
    if samples.size == 0 or sr <= 0:
        return {
            "duration_sec": 0.0,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "p98_db": -90.0,
            "noise_floor_db": -90.0,
            "estimated_snr_db": 0.0,
            "hf_energy_ratio": 0.0,
            "lf_rumble_ratio": 0.0,
            "crest_db": 0.0,
            "transient_attack_db": 0.0,
            "transient_impact_detected": False,
            "mic_blow_detected": False,
            "low_clarity_audio": False,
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
    rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(samples * samples))), 1e-5))
    peak_db = 20.0 * math.log10(max(float(np.max(abs_samples)), 1e-5))
    clipping_ratio = float(np.mean(abs_samples >= 0.98))

    energy = _analyze_frame_energy(samples, sr, rms_db)
    hf_energy_ratio, lf_rumble_ratio = _compute_spectral_ratios(samples, sr)
    crest_db, transient_attack_db, transient_impact_detected = _analyze_transient_impact(
        samples, sr, rms_db, peak_db
    )
    mic_blow_detected = bool(
        duration_sec >= 0.5 and lf_rumble_ratio >= 0.38 and peak_db >= -14.0
    )
    overlap_ratio, switch_rate = _analyze_dialogue_turns(segments, duration_sec)

    cleaned_text = _CLEAN_TEXT_RE.sub("", text or "")
    active_sec = max(0.25, duration_sec * (1.0 - energy["silence_ratio"]))
    speech_rate_cps = float(len(cleaned_text)) / active_sec if cleaned_text else 0.0

    anomalies: list[str] = []
    is_dead_mic = duration_sec >= 1.5 and (rms_db < -55.0 or energy["silence_ratio"] >= 0.98)
    if is_dead_mic:
        anomalies.append("mic_muted_or_dead")
    elif duration_sec >= 5.0 and energy["max_silence_sec"] >= 8.0:
        anomalies.append("prolonged_silence")
    if energy["loudness_spike_db"] >= 15.0 and peak_db >= -3.0 and energy["p98_db"] >= -10.5:
        anomalies.append("sudden_loud_spike")
    if clipping_ratio >= 0.01:
        anomalies.append("audio_clipping")
    if speech_rate_cps >= 8.5 and len(cleaned_text) >= 12:
        anomalies.append("abnormally_fast_speech")
    if overlap_ratio >= 0.12:
        anomalies.append("heavy_speaker_overlap")
    if switch_rate >= 24.0 and len(segments or []) >= 6:
        anomalies.append("frequent_interruption")

    low_clarity_audio = bool(
        duration_sec >= 1.0
        and not is_dead_mic
        and (
            (energy["noise_floor_db"] >= -34.0 and energy["estimated_snr_db"] < 18.0)
            or (hf_energy_ratio < 0.005 and energy["noise_floor_db"] >= -34.5 and rms_db < -16.0)
        )
    )

    return {
        "duration_sec": round(duration_sec, 3),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "p98_db": round(energy["p98_db"], 2),
        "noise_floor_db": round(energy["noise_floor_db"], 2),
        "estimated_snr_db": round(energy["estimated_snr_db"], 2),
        "hf_energy_ratio": round(hf_energy_ratio, 5),
        "lf_rumble_ratio": round(lf_rumble_ratio, 5),
        "crest_db": round(crest_db, 2),
        "transient_attack_db": round(transient_attack_db, 2),
        "transient_impact_detected": transient_impact_detected,
        "mic_blow_detected": mic_blow_detected,
        "low_clarity_audio": low_clarity_audio,
        "loudness_spike_db": round(energy["loudness_spike_db"], 2),
        "clipping_ratio": round(clipping_ratio, 5),
        "silence_ratio": round(energy["silence_ratio"], 4),
        "max_silence_sec": round(energy["max_silence_sec"], 2),
        "speech_rate_cps": round(speech_rate_cps, 2),
        "speaker_overlap_ratio": round(overlap_ratio, 4),
        "turn_switch_rate_per_min": round(switch_rate, 2),
        "anomalies": anomalies,
    }
