"""Resident in-process Qwen-Audio-3.1-Jev HF engine with single-pass audio encoding."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .presets import JevTaskSpec
from .protocol import _build_official_request, _normalize_jev_output

logger = logging.getLogger("jev-engine")

__all__ = ["JevEngine", "_build_official_request", "_normalize_jev_output", "_remove_dc_and_mains_hum"]


@lru_cache(maxsize=8)
def _hum_filter_sos(sample_rate: int) -> np.ndarray:
    """2nd-order 55Hz high-pass + 50Hz mains-hum notch SOS filter (preserves >=80Hz vocals)."""
    from scipy.signal import butter, iirnotch, tf2sos

    nyq = 0.5 * float(sample_rate)
    hpf_sos = butter(2, 55.0 / nyq, btype="highpass", output="sos")
    b_notch, a_notch = iirnotch(50.0, 8.0, fs=float(sample_rate))
    notch_sos = tf2sos(b_notch, a_notch)
    return np.vstack([hpf_sos, notch_sos])


def _remove_dc_and_mains_hum(waveform: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Remove DC offset and 50Hz AC mains hum without thinning >=80Hz male vocal fundamentals."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    centered = arr - float(np.mean(arr))
    if centered.size < 64 or sample_rate < 4000:
        return np.clip(centered, -1.0, 1.0).astype(np.float32)
    try:
        from scipy.signal import sosfilt

        filtered = sosfilt(_hum_filter_sos(int(sample_rate)), centered)
        return np.clip(np.asarray(filtered, dtype=np.float32), -1.0, 1.0)
    except Exception:
        return np.clip(centered, -1.0, 1.0).astype(np.float32)


def _load_mono_16k_float32(
    audio_path: str, *, start_sec: Optional[float] = None, end_sec: Optional[float] = None
) -> np.ndarray:
    """Read whole file or exact [start_sec, end_sec] slice as mono 16kHz float32."""
    import soundfile as sf

    try:
        info = sf.info(audio_path)
        sr = int(info.samplerate)
        start_frame = int(max(0.0, start_sec) * sr) if start_sec is not None else 0
        stop_frame = int(end_sec * sr) if end_sec is not None else None
        data, sr = sf.read(
            audio_path, start=start_frame, stop=stop_frame, dtype="float32", always_2d=False
        )
    except Exception:
        import librosa

        offset = max(0.0, float(start_sec or 0.0))
        duration = (float(end_sec) - offset) if end_sec is not None else None
        data, _ = librosa.load(audio_path, sr=16000, mono=True, offset=offset, duration=duration)
        return np.asarray(data, dtype=np.float32)

    if data.ndim > 1:
        data = data.mean(axis=-1)
    arr = np.asarray(data, dtype=np.float32)
    if sr != 16000 and arr.size > 0:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32)
    return arr


class JevEngine:
    """Resident in-process Qwen-Audio-3.1-Jev HF engine with single-pass audio encoder reuse."""

    def __init__(self, model_dir: str, variant: str = "qwen-audio-3.1-jev-tiny") -> None:
        self.model_dir = model_dir
        self.variant = variant
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self.ready: bool = False

    def load(self) -> None:
        if self.ready:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(
                f"Jev model directory not found: {self.model_dir}. "
                "Download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny first."
            )
        jev_root = os.getenv("JEV_REPO_DIR", "/opt/Qwen-Audio-Jev")
        for extra_path in (jev_root, os.path.join(jev_root, "src")):
            if os.path.isdir(extra_path) and extra_path not in sys.path:
                sys.path.insert(0, extra_path)

        device = os.getenv("DEVICE", "cuda:0")
        try:
            from app.core.device import apply_jev_vram_budget, detect_device

            device = detect_device(device)
            apply_jev_vram_budget(device)
        except Exception as exc:
            logger.warning("Skipping Jev VRAM budget cap: %s", exc)
        self._device = device

        import torch
        from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision  # type: ignore[import-not-found]
        from qwen_audio_jev.hf.processing_jev import JevProcessor  # type: ignore[import-not-found]
        from qwen_audio_jev.hf_runner import inspect_hf_checkpoint  # type: ignore[import-not-found]

        logger.info("Loading resident HF Qwen-Audio-Jev (%s) from %s on %s ...", self.variant, self.model_dir, device)
        started = time.perf_counter()
        checkpoint = Path(self.model_dir).resolve()
        inspect_hf_checkpoint(checkpoint, variant=self.variant)
        self._processor = JevProcessor.from_pretrained(checkpoint, max_length=2048, local_files_only=True)
        self._processor._prepare_frontend()
        # Explicitly pass use_kernels=False so transformers>=5.3 never tries to fetch
        # 'kernels-community/fla' from Hugging Face Hub in air-gapped offline mode.
        self._model = JevForAudioDecision.from_pretrained(
            checkpoint,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
            device_map={"": device},
            local_files_only=True,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        self._model.eval()
        self.ready = True
        logger.info("Resident HF Qwen-Audio-Jev ready in %.2fs", time.perf_counter() - started)

    def _run_task_with_cached_audio(
        self, spec: JevTaskSpec, acoustic_tokens: Any, audio_token_count: int
    ) -> dict[str, Any]:
        import torch
        from qwen_audio_jev.hf.streaming_jev import probabilities_for  # type: ignore[import-not-found]
        from qwen_audio_jev.protocol import _prompt_bundle, answer_for  # type: ignore[import-not-found]

        req = _build_official_request(spec)
        bundle = _prompt_bundle(
            req["task"],
            req["question"],
            req["criteria"],
            req["question_id"],
            [{"id": "audio_0", "role": "input"}],
            {"0": {"path": "memory", "start": 0, "duration": -1.0, "token_mode": "c"}},
            ["<|audio_start|><|FUNAUDIO:0|><|audio_end|>"],
            streaming=False,
        )
        system_msg = bundle["example"]["messages"][0]["content"]
        encode = self._processor.tokenizer.encode
        prefix_ids = encode(f"<|im_start|>system\n{system_msg}<|im_end|>\n")
        prefix_ids.extend(encode("<|im_start|>user\n<|audio_start|>"))
        begin = len(prefix_ids)
        suffix_ids = encode("<|audio_end|><decide>")
        input_ids_list = prefix_ids + ([0] * audio_token_count) + suffix_ids
        if len(input_ids_list) > self._processor.max_length:
            raise ValueError(f"Jev prompt + audio tokens ({len(input_ids_list)}) exceed max_length")

        input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=self._device)
        embeds = self._model.get_input_embeddings()(input_ids)
        embeds[0, begin : begin + audio_token_count] = acoustic_tokens.to(embeds.device, embeds.dtype)
        hidden = self._model._decoder(inputs_embeds=embeds, use_cache=False).last_hidden_state
        output = self._model._head_output(hidden[:, len(input_ids_list) - 1])

        probs = probabilities_for(output, req["task"], len(req["criteria"]), streaming=False)
        raw_ans = answer_for(
            req["task"], req["criteria"], probs, score_values=req.get("score_values")
        )
        return _normalize_jev_output(spec, raw_ans)

    def decide_waveform(
        self, waveform_16k: np.ndarray, tasks: list[JevTaskSpec]
    ) -> dict[str, dict[str, Any]]:
        """Evaluate all tasks on a 16kHz mono float32 waveform with single-pass audio encoding."""
        if not self.ready or self._model is None or self._processor is None:
            raise RuntimeError("Jev engine is not loaded")
        if waveform_16k.size == 0:
            raise ValueError("Empty waveform for Jev inference")

        import torch

        if os.getenv("JEV_HUM_FILTER_ENABLED", "true").strip().lower() not in {"0", "false", "no"}:
            waveform_16k = _remove_dc_and_mains_hum(waveform_16k, sample_rate=16000)

        with self._lock, torch.inference_mode():
            wave_t = torch.from_numpy(np.ascontiguousarray(waveform_16k, dtype=np.float32))
            features, lengths = self._processor.frontend(wave_t[None, :], [wave_t.numel()])
            mel = features[0]
            token_count = self._processor._audio_token_count(int(lengths[0]))
            speech = mel.transpose(0, 1).contiguous()
            acoustic_tokens = self._model.encode_audio([speech])[0]
            if len(acoustic_tokens) != token_count:
                token_count = len(acoustic_tokens)
            return {
                spec.id: self._run_task_with_cached_audio(spec, acoustic_tokens, token_count)
                for spec in tasks
            }

    def decide(self, audio_path: str, tasks: list[JevTaskSpec]) -> dict[str, dict[str, Any]]:
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        return self.decide_waveform(_load_mono_16k_float32(audio_path), tasks)

    def decide_pcm(
        self, pcm_bytes: bytes, sample_rate: int, tasks: list[JevTaskSpec]
    ) -> dict[str, dict[str, Any]]:
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            raise ValueError("Empty PCM16 payload")
        waveform = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        if sample_rate != 16000:
            import librosa

            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000).astype(np.float32)
        return self.decide_waveform(waveform, tasks)

    def decide_windows(
        self, audio_path: str, windows: list[dict[str, Any]], tasks: list[JevTaskSpec]
    ) -> list[dict[str, Any]]:
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        out: list[dict[str, Any]] = []
        for win in windows:
            start_sec, end_sec = float(win["start_sec"]), float(win["end_sec"])
            waveform = _load_mono_16k_float32(audio_path, start_sec=start_sec, end_sec=end_sec)
            if waveform.size == 0:
                continue
            out.append(
                {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "reason": str(win.get("reason") or ""),
                    "results": self.decide_waveform(waveform, tasks),
                }
            )
        return out

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            self.ready = False
