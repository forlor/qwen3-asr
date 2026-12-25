"""Clean solo voice clip extraction + dialogue semantic role identification.

Extracts clean non-overlapping 5-10s solo reference clips for each speaker from
mono mixed officer-inmate conversations (using Nemotron frame probabilities) and
identifies speaker roles automatically via external LLM (Qwen4-25B-A3B).
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import soundfile as sf

from app.services.translation import get_translation_service

logger = logging.getLogger(__name__)

VALID_ROLES = {"officer", "inmate", "unknown", "custom", "preset"}


@dataclass(frozen=True)
class SoloClipCandidate:
    start_sec: float
    end_sec: float
    duration_sec: float
    score: float
    mean_target_prob: float
    max_other_prob: float
    snr_score: float


@dataclass(frozen=True)
class RoleClassification:
    speaker_label: str
    role: str
    confidence: float
    reason: str


def _merge_small_gaps(
    mask: np.ndarray,
    other_ok: np.ndarray,
    max_gap_frames: int,
) -> np.ndarray:
    """Bridge brief intra-sentence pauses where no other speaker is active."""
    result = mask.copy()
    n = len(result)
    i = 0
    while i < n:
        if not result[i]:
            i += 1
            continue
        # Move to end of True run
        while i < n and result[i]:
            i += 1
        gap_start = i
        while i < n and not result[i]:
            i += 1
        gap_end = i
        if gap_end < n and (gap_end - gap_start) <= max_gap_frames:
            if np.all(other_ok[gap_start:gap_end]):
                result[gap_start:gap_end] = True
    return result


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < n and mask[i]:
            i += 1
        runs.append((start, i))
    return runs


def _waveform_quality(segment: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Return (quality_score in [0,1], estimated_snr_db) for a mono float waveform."""
    if segment.size == 0:
        return 0.0, 0.0
    frame_len = max(1, int(0.02 * sample_rate))
    n_frames = len(segment) // frame_len
    if n_frames < 1:
        rms = float(np.sqrt(np.mean(segment**2)) + 1e-8)
        return min(1.0, rms * 10.0), 0.0

    trimmed = segment[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-10)
    peak = float(np.max(np.abs(segment)))
    p10 = float(np.percentile(frame_rms, 10))
    p85 = float(np.percentile(frame_rms, 85))
    snr_db = float(20.0 * math.log10((p85 + 1e-6) / (p10 + 1e-6)))
    snr_norm = max(0.0, min(1.0, (snr_db - 4.0) / 26.0))

    # Speech activity ratio: fraction of frames clearly above noise floor.
    active_thresh = max(0.008, p10 * 2.2)
    activity_ratio = float(np.mean(frame_rms >= active_thresh))

    # Penalize near-silence and heavy clipping.
    rms_overall = float(np.sqrt(np.mean(segment**2)))
    loudness_ok = 1.0 if 0.015 <= rms_overall <= 0.45 else max(0.2, min(1.0, rms_overall / 0.015))
    clip_penalty = 0.6 if peak >= 0.99 else 1.0

    quality = (0.45 * snr_norm + 0.35 * activity_ratio + 0.20 * loudness_ok) * clip_penalty
    return float(max(0.0, min(1.0, quality))), float(round(snr_db, 2))


def find_best_solo_interval(
    *,
    probabilities: np.ndarray,
    frame_seconds: float,
    speaker_col: int,
    audio: np.ndarray,
    sample_rate: int,
    min_sec: float = 5.0,
    max_sec: float = 10.0,
    target_sec: float = 7.0,
) -> Optional[SoloClipCandidate]:
    """Select the cleanest non-overlapping solo window for one speaker from Nemotron frame probs."""
    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        return None
    if not 0 <= speaker_col < probabilities.shape[1]:
        return None

    target_probs = probabilities[:, speaker_col]
    if probabilities.shape[1] > 1:
        other_cols = [c for c in range(probabilities.shape[1]) if c != speaker_col]
        max_other = np.max(probabilities[:, other_cols], axis=1)
    else:
        max_other = np.zeros_like(target_probs)

    # Multi-pass relaxation: prefer strict non-overlap 5-10s, gracefully relax on short clips.
    passes = [
        (0.85, 0.10, min_sec),
        (0.75, 0.15, min(3.0, min_sec)),
        (0.60, 0.25, min(2.0, min_sec)),
    ]
    # Bridge brief breath/clause pauses up to 0.45s as long as other speakers are silent.
    max_gap_frames = max(1, int(round(0.45 / frame_seconds)))
    hop_frames = max(1, int(round(0.5 / frame_seconds)))

    best: Optional[SoloClipCandidate] = None
    for t_thresh, o_thresh, pass_min_sec in passes:
        raw_mask = (target_probs >= t_thresh) & (max_other <= o_thresh)
        other_ok = max_other <= o_thresh
        merged_mask = _merge_small_gaps(raw_mask, other_ok, max_gap_frames)
        runs = _contiguous_runs(merged_mask)

        min_frames = max(1, int(round(pass_min_sec / frame_seconds)))
        max_frames = max(min_frames, int(round(max_sec / frame_seconds)))
        target_frames = max(min_frames, min(max_frames, int(round(target_sec / frame_seconds))))

        for run_start, run_end in runs:
            run_len = run_end - run_start
            if run_len < min_frames:
                continue

            if run_len <= max_frames:
                windows = [(run_start, run_end)]
            else:
                win_len = target_frames
                windows = [
                    (pos, pos + win_len)
                    for pos in range(run_start, run_end - win_len + 1, hop_frames)
                ]
                if windows[-1][1] < run_end:
                    windows.append((run_end - win_len, run_end))

            for w_start, w_end in windows:
                start_sec = w_start * frame_seconds
                end_sec = min(len(audio) / sample_rate, w_end * frame_seconds)
                dur = end_sec - start_sec
                if dur <= 0.5:
                    continue

                mean_t = float(np.mean(target_probs[w_start:w_end]))
                peak_o = float(np.max(max_other[w_start:w_end]))
                mean_o = float(np.mean(max_other[w_start:w_end]))
                purity = max(0.0, min(1.0, mean_t - 1.5 * mean_o - 0.3 * peak_o))

                # Duration score peaks around target_sec (7s).
                dur_diff = abs(dur - target_sec)
                dur_score = max(0.0, 1.0 - dur_diff / max(target_sec, 1.0))

                s_idx = max(0, int(round(start_sec * sample_rate)))
                e_idx = min(len(audio), int(round(end_sec * sample_rate)))
                wave_score, snr_db = _waveform_quality(audio[s_idx:e_idx], sample_rate)

                combined = 0.45 * purity + 0.35 * wave_score + 0.20 * dur_score
                cand = SoloClipCandidate(
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    duration_sec=round(dur, 3),
                    score=round(combined, 4),
                    mean_target_prob=round(mean_t, 4),
                    max_other_prob=round(peak_o, 4),
                    snr_score=snr_db,
                )
                if best is None or cand.score > best.score:
                    best = cand

        if best is not None:
            return best

    return best


def crop_audio_clip(
    source_path: str,
    *,
    start_sec: float,
    end_sec: float,
    dest_path: str,
    target_sr: int = 24000,
    channel: Optional[int] = None,
) -> float:
    """Crop [start_sec, end_sec] from source_path and write mono PCM16 WAV at target_sr."""
    import librosa

    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    if channel is not None:
        data, sr = sf.read(source_path, always_2d=True, dtype="float32")
        ch_idx = max(0, min(channel, data.shape[1] - 1))
        mono = data[:, ch_idx]
        s_idx = max(0, int(round(start_sec * sr)))
        e_idx = min(len(mono), int(round(end_sec * sr)))
        clip = mono[s_idx:e_idx]
        if sr != target_sr and clip.size > 0:
            clip = librosa.resample(clip, orig_sr=sr, target_sr=target_sr)
    else:
        duration = max(0.1, end_sec - start_sec)
        clip, _ = librosa.load(
            source_path,
            sr=target_sr,
            mono=True,
            offset=max(0.0, start_sec),
            duration=duration,
        )

    if clip.size == 0:
        raise ValueError(f"Cropped audio clip is empty ({start_sec}s - {end_sec}s)")

    # Normalize gently (cap gain at 4x) so quiet room hum isn't over-amplified into CosyVoice3 prompts.
    peak = float(np.max(np.abs(clip)))
    if 0.005 < peak < 0.20:
        gain = min(4.0, 0.35 / peak)
        clip = np.clip(clip * gain, -0.95, 0.95)

    sf.write(dest_path, clip, target_sr, subtype="PCM_16")
    return round(len(clip) / target_sr, 3)


def parse_channel_mapping(raw: Optional[str]) -> dict[int, str]:
    """Parse 'left:officer,right:inmate' or '0:officer,1:inmate' into {channel_idx: role}."""
    if not raw or not raw.strip():
        return {}
    mapping: dict[int, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if ":" not in item:
            continue
        ch_str, role = item.split(":", 1)
        ch_key = ch_str.strip().lower()
        role_val = role.strip().lower()
        if ch_key in {"left", "l", "0"}:
            mapping[0] = role_val
        elif ch_key in {"right", "r", "1"}:
            mapping[1] = role_val
    return mapping


def find_best_channel_slice(
    mono_audio: np.ndarray,
    sample_rate: int,
    *,
    min_sec: float = 5.0,
    max_sec: float = 10.0,
    target_sec: float = 7.0,
) -> Optional[SoloClipCandidate]:
    """Find best active speech window on an isolated single-speaker stereo channel."""
    total_sec = len(mono_audio) / sample_rate
    if total_sec < 1.0:
        return None
    win_sec = min(total_sec, target_sec)
    if total_sec <= max_sec:
        score, snr_db = _waveform_quality(mono_audio, sample_rate)
        return SoloClipCandidate(
            start_sec=0.0,
            end_sec=round(total_sec, 3),
            duration_sec=round(total_sec, 3),
            score=round(score, 4),
            mean_target_prob=1.0,
            max_other_prob=0.0,
            snr_score=snr_db,
        )

    step = max(1, int(0.5 * sample_rate))
    win = int(win_sec * sample_rate)
    best: Optional[SoloClipCandidate] = None
    for pos in range(0, len(mono_audio) - win + 1, step):
        seg = mono_audio[pos : pos + win]
        score, snr_db = _waveform_quality(seg, sample_rate)
        cand = SoloClipCandidate(
            start_sec=round(pos / sample_rate, 3),
            end_sec=round((pos + win) / sample_rate, 3),
            duration_sec=round(win / sample_rate, 3),
            score=round(score, 4),
            mean_target_prob=1.0,
            max_other_prob=0.0,
            snr_score=snr_db,
        )
        if best is None or cand.score > best.score:
            best = cand
    return best


def _format_dialogue_for_role_id(
    turns: Sequence[dict[str, Any]], max_turns: int = 25, max_chars: int = 3500
) -> str:
    lines: list[str] = []
    total_chars = 0
    for turn in turns[:max_turns]:
        speaker = turn.get("speaker") or "未知说话人"
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", 0.0))
        line = f"[{speaker}] ({start:.1f}s-{end:.1f}s): {text}"
        if total_chars + len(line) > max_chars and lines:
            break
        lines.append(line)
        total_chars += len(line)
    return "\n".join(lines)


async def identify_dialogue_roles(
    turns: Sequence[dict[str, Any]],
    speaker_labels: Sequence[str],
    *,
    context_hint: str = "",
    llm_complete_json: Optional[Callable[..., Any]] = None,
) -> dict[str, RoleClassification]:
    """Identify officer vs inmate roles semantically from dialogue transcript using external LLM."""
    default_unknown = {
        label: RoleClassification(
            speaker_label=label,
            role="unknown",
            confidence=0.0,
            reason="对话内容不足或角色识别模型未配置",
        )
        for label in speaker_labels
    }
    transcript_block = _format_dialogue_for_role_id(turns)
    if not transcript_block.strip() or not speaker_labels:
        return default_unknown

    if llm_complete_json is None:
        svc = get_translation_service()
        if not svc.is_configured:
            logger.info(
                "Translation/LLM API not configured; skipping semantic role identification"
            )
            return default_unknown
        llm_complete_json = svc.complete_json

    system_prompt = (
        "你是一位专业的监管场所个别谈话对话分析专家。"
        "下面是一段监区民警（officer）与在押人员/罪犯（inmate）之间的谈话转写记录。"
        "请根据语义、称呼、问答主导权、语气和内容判断每个说话人的身份角色。\n"
        "判断依据示例：\n"
        "- officer（民警）：主导发问、了解改造/生活/思想动态、宣讲监规纪律、作出要求或教育引导。\n"
        "- inmate（罪犯/在押人员）：称呼对方为警官/管教/干部/队长、回答个人情况、汇报改造表现、表达认罪或诉求。\n"
        "- 若语料过短或双方身份无法确定，请将 role 标为 unknown 并给出较低的 confidence。\n\n"
        "必须严格返回 JSON 对象，不要输出任何额外解释，格式如下：\n"
        "{\n"
        '  "speakers": {\n'
        '    "说话人1": {"role": "officer", "confidence": 0.95, "reason": "简短中文理由"},\n'
        '    "说话人2": {"role": "inmate", "confidence": 0.95, "reason": "简短中文理由"}\n'
        "  }\n"
        "}"
    )
    user_parts = [f"待识别说话人列表：{', '.join(speaker_labels)}"]
    if context_hint.strip():
        user_parts.append(f"业务补充背景：{context_hint.strip()}")
    user_parts.append("谈话转写如下：\n" + transcript_block)
    user_prompt = "\n\n".join(user_parts)

    try:
        raw = await llm_complete_json(
            system_prompt=system_prompt, user_prompt=user_prompt, max_tokens=768
        )
    except Exception as exc:
        logger.warning("Dialogue semantic role identification failed: %s", exc)
        return {
            label: RoleClassification(
                speaker_label=label,
                role="unknown",
                confidence=0.0,
                reason=f"角色识别调用失败: {exc}",
            )
            for label in speaker_labels
        }

    speakers_obj = raw.get("speakers", raw) if isinstance(raw, dict) else {}
    if not isinstance(speakers_obj, dict):
        return default_unknown

    results: dict[str, RoleClassification] = {}
    for label in speaker_labels:
        entry = speakers_obj.get(label)
        if not isinstance(entry, dict):
            results[label] = default_unknown[label]
            continue
        role_val = str(entry.get("role") or "unknown").strip().lower()
        if role_val not in {"officer", "inmate", "unknown"}:
            role_val = "unknown"
        try:
            conf = float(entry.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        reason = str(entry.get("reason") or "").strip() or "基于对话语义特征判断"
        results[label] = RoleClassification(
            speaker_label=label,
            role=role_val,
            confidence=round(conf, 4),
            reason=reason,
        )
    return results


def sanitize_filename_token(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", value or "speaker")
    return cleaned.strip("_") or "speaker"
