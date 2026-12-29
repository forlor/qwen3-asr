"""Reference prompt audio purification for Fun-CosyVoice3 zero-shot cloning.

Applies zero extra VRAM DSP cleanup before 24kHz WAV serialization:
1. DC-offset removal + 2nd-order 75Hz high-pass + 50Hz AC mains-hum notch
2. Gentle broadband noise reduction via FFmpeg ``afftdn`` (only when noise floor is elevated)
3. Dead-silence outer trimming preserving natural breath margin
4. Post-denoise speech RMS normalization (capped gain, safe headroom)
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["clean_reference_waveform", "write_clean_prompt_wav_24k"]


@lru_cache(maxsize=8)
def _prompt_filter_sos(sample_rate: int) -> np.ndarray:
    """Build 75Hz 2nd-order high-pass + 50Hz mains-hum notch filter in SOS form."""
    from scipy.signal import butter, iirnotch, tf2sos

    nyq = 0.5 * float(sample_rate)
    hpf_sos = butter(2, min(75.0 / nyq, 0.9), btype="highpass", output="sos")
    b_notch, a_notch = iirnotch(50.0, 10.0, fs=float(sample_rate))
    notch_sos = tf2sos(b_notch, a_notch)
    return np.vstack([hpf_sos, notch_sos])


def _remove_hum_and_rumble(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Subtract DC offset and filter sub-75Hz rumble + 50Hz AC mains hum."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    centered = arr - float(np.mean(arr))
    if centered.size < 32 or sample_rate < 4000:
        return np.clip(centered, -1.0, 1.0).astype(np.float32)
    try:
        from scipy.signal import sosfilt, sosfiltfilt

        sos = _prompt_filter_sos(int(sample_rate))
        if centered.size >= 64:
            filtered = sosfiltfilt(sos, centered)
        else:
            filtered = sosfilt(sos, centered)
        return np.clip(np.asarray(filtered, dtype=np.float32), -1.0, 1.0)
    except Exception:
        return np.clip(centered, -1.0, 1.0).astype(np.float32)


def _needs_broadband_denoise(audio: np.ndarray, sample_rate: int) -> bool:
    """True only when real speech has an elevated stationary noise floor."""
    if audio.size < int(0.5 * sample_rate):
        return False
    frame_len = max(1, int(0.02 * sample_rate))
    n_frames = audio.size // frame_len
    if n_frames < 8:
        return False
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
    p10 = float(np.percentile(frame_rms, 10))
    p85 = float(np.percentile(frame_rms, 85))
    if p10 < 0.0025 or p85 <= p10 * 1.8:
        return False
    snr_db = 20.0 * math.log10((p85 + 1e-8) / (p10 + 1e-8))
    return snr_db < 28.0


def _ffmpeg_afftdn_denoise(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Run conservative FFmpeg FFT denoiser when available; return input unchanged on error."""
    if not shutil.which("ffmpeg"):
        return audio
    try:
        in_rms = float(np.sqrt(np.mean(audio**2)) + 1e-8)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(int(sample_rate)),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-af",
                "afftdn=nr=10:nf=-32:tn=1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=np.asarray(audio, dtype="<f4").tobytes(),
            capture_output=True,
            check=True,
            timeout=15,
        )
        out = np.frombuffer(proc.stdout, dtype="<f4").copy()
        if out.size == 0 or not np.all(np.isfinite(out)):
            return audio
        out_rms = float(np.sqrt(np.mean(out**2)) + 1e-8)
        if out_rms < in_rms * 0.25:
            return audio
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    except Exception as exc:
        logger.debug("FFmpeg afftdn skipped: %s", exc)
        return audio


def _trim_outer_silence(
    audio: np.ndarray, sample_rate: int, margin_sec: float = 0.08
) -> np.ndarray:
    """Trim >0.25s dead lead/tail silence while keeping natural margin around speech."""
    min_keep = int(0.5 * sample_rate)
    if audio.size <= min_keep:
        return audio
    frame_len = max(1, int(0.02 * sample_rate))
    n_frames = audio.size // frame_len
    if n_frames < 15:
        return audio
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
    p10 = float(np.percentile(frame_rms, 10))
    thresh = max(0.003, p10 * 1.5)
    active = np.flatnonzero(frame_rms >= thresh)
    if active.size == 0:
        return audio

    margin = int(round(margin_sec * sample_rate))
    min_dead = int(0.25 * sample_rate)
    s_idx = int(active[0]) * frame_len
    e_idx = min(audio.size, int(active[-1] + 1) * frame_len)
    start = max(0, s_idx - margin) if s_idx > min_dead else 0
    end = min(audio.size, e_idx + margin) if (audio.size - e_idx) > min_dead else audio.size
    if (end - start) < min_keep:
        return audio
    return audio[start:end]


def _normalize_clean_speech(audio: np.ndarray) -> np.ndarray:
    """Normalize cleaned speech toward ~-21 dBFS RMS with peak ceiling and 3.5x gain cap."""
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    if rms < 0.002 or peak <= 0.0:
        return np.clip(audio, -0.98, 0.98).astype(np.float32)
    gain = min(3.5, 0.09 / rms, 0.85 / peak)
    if gain > 1.05 or peak > 0.85:
        scaled = audio * gain
        return np.clip(scaled, -0.98, 0.98).astype(np.float32)
    return np.clip(audio, -0.98, 0.98).astype(np.float32)


def clean_reference_waveform(
    audio: np.ndarray, sample_rate: int = 24000, *, denoise: bool = True
) -> np.ndarray:
    """Apply DC/hum filtering, optional afftdn denoise, edge trim, and safe normalization."""
    cleaned = _remove_hum_and_rumble(audio, sample_rate)
    if denoise and _needs_broadband_denoise(cleaned, sample_rate):
        cleaned = _ffmpeg_afftdn_denoise(cleaned, sample_rate)
    cleaned = _trim_outer_silence(cleaned, sample_rate)
    return _normalize_clean_speech(cleaned)


def write_clean_prompt_wav_24k(
    src_path: str, dst_path: str, *, denoise: bool = True
) -> float:
    """Decode any audio file, purify it at 24kHz mono, and save as PCM16 WAV."""
    import librosa
    import soundfile as sf

    audio, _ = librosa.load(src_path, sr=24000, mono=True)
    if audio.size == 0:
        raise ValueError("Reference audio is empty")
    cleaned = clean_reference_waveform(audio, sample_rate=24000, denoise=denoise)
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst_path, cleaned, 24000, subtype="PCM_16")
    return round(len(cleaned) / 24000.0, 3)
