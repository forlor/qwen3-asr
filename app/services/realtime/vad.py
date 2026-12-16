"""Lightweight streaming speech boundary detection (Silero Neural VAD + RMS fallback)."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

SILERO_SAMPLE_RATE = 16000
SILERO_FRAME_SAMPLES = 512  # 32 ms at 16 kHz


@dataclass(frozen=True)
class VADStep:
    has_speech: bool
    is_speech_active: bool
    speech_started: bool
    should_end_utterance: bool
    silence_ms: int
    speech_prob: float


class SpeechBoundaryDetector:
    """Common per-session speech boundary detector interface."""

    def feed(self, audio_16k_f32: np.ndarray) -> VADStep:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


class RMSVADBackend(SpeechBoundaryDetector):
    """Deterministic low-overhead RMS energy pause detector (fallback backend)."""

    def __init__(
        self,
        *,
        rms_threshold: float = 0.004,
        min_silence_ms: int = 320,
        sample_rate: int = SILERO_SAMPLE_RATE,
    ) -> None:
        self.rms_threshold = float(rms_threshold)
        self.min_silence_samples = max(1, int(min_silence_ms * sample_rate / 1000))
        self.sample_rate = sample_rate
        self.quiet_samples = 0
        self.has_speech = False
        self.is_speech_active = False

    def reset(self) -> None:
        self.quiet_samples = 0
        self.has_speech = False
        self.is_speech_active = False

    def feed(self, audio_16k_f32: np.ndarray) -> VADStep:
        if len(audio_16k_f32) == 0:
            silence_ms = int(self.quiet_samples * 1000 / self.sample_rate)
            return VADStep(
                has_speech=self.has_speech,
                is_speech_active=self.is_speech_active,
                speech_started=False,
                should_end_utterance=(
                    self.has_speech and self.quiet_samples >= self.min_silence_samples
                ),
                silence_ms=silence_ms,
                speech_prob=1.0 if self.is_speech_active else 0.0,
            )

        rms = float(np.sqrt(np.mean(np.square(audio_16k_f32))))
        was_speech = self.has_speech
        if rms < self.rms_threshold:
            self.quiet_samples += len(audio_16k_f32)
            self.is_speech_active = False
            prob = 0.0
        else:
            self.quiet_samples = 0
            self.has_speech = True
            self.is_speech_active = True
            prob = 1.0

        silence_ms = int(self.quiet_samples * 1000 / self.sample_rate)
        return VADStep(
            has_speech=self.has_speech,
            is_speech_active=self.is_speech_active,
            speech_started=(not was_speech and self.has_speech),
            should_end_utterance=(
                self.has_speech and self.quiet_samples >= self.min_silence_samples
            ),
            silence_ms=silence_ms,
            speech_prob=prob,
        )


class NeuralFrameVAD(SpeechBoundaryDetector):
    """Streaming frame-level neural VAD (512-sample / 32ms frames at 16kHz).

    Accepts any callable frame scorer `(frame_512_f32) -> float` (e.g. Silero VAD)
    so per-session hidden state stays isolated and unit tests can inject deterministic scorers.
    """

    def __init__(
        self,
        frame_scorer: Callable[[np.ndarray], float],
        *,
        reset_scorer: Optional[Callable[[], None]] = None,
        threshold: float = 0.5,
        min_silence_ms: int = 320,
        frame_samples: int = SILERO_FRAME_SAMPLES,
        sample_rate: int = SILERO_SAMPLE_RATE,
    ) -> None:
        self._frame_scorer = frame_scorer
        self._reset_scorer = reset_scorer
        self.threshold = float(threshold)
        self.neg_threshold = max(0.05, self.threshold - 0.15)
        self.min_silence_samples = max(1, int(min_silence_ms * sample_rate / 1000))
        self.frame_samples = frame_samples
        self.sample_rate = sample_rate
        self._buffer = np.empty(0, dtype=np.float32)
        self.quiet_samples = 0
        self.has_speech = False
        self.is_speech_active = False
        self.last_prob = 0.0

    def reset(self) -> None:
        self._buffer = np.empty(0, dtype=np.float32)
        self.quiet_samples = 0
        self.has_speech = False
        self.is_speech_active = False
        self.last_prob = 0.0
        if self._reset_scorer is not None:
            self._reset_scorer()

    def feed(self, audio_16k_f32: np.ndarray) -> VADStep:
        speech_started = False
        if len(audio_16k_f32):
            chunk = np.asarray(audio_16k_f32, dtype=np.float32)
            self._buffer = (
                np.concatenate([self._buffer, chunk]) if len(self._buffer) else chunk
            )
            offset = 0
            while len(self._buffer) - offset >= self.frame_samples:
                frame = self._buffer[offset : offset + self.frame_samples]
                offset += self.frame_samples
                prob = float(self._frame_scorer(frame))
                self.last_prob = prob
                if prob >= self.threshold or (
                    self.is_speech_active and prob >= self.neg_threshold
                ):
                    if not self.has_speech:
                        speech_started = True
                    self.has_speech = True
                    self.is_speech_active = True
                    self.quiet_samples = 0
                else:
                    self.is_speech_active = False
                    if self.has_speech:
                        self.quiet_samples += self.frame_samples
            if offset:
                self._buffer = self._buffer[offset:]

        silence_ms = int(self.quiet_samples * 1000 / self.sample_rate)
        return VADStep(
            has_speech=self.has_speech,
            is_speech_active=self.is_speech_active,
            speech_started=speech_started,
            should_end_utterance=(
                self.has_speech and self.quiet_samples >= self.min_silence_samples
            ),
            silence_ms=silence_ms,
            speech_prob=self.last_prob,
        )


_silero_factory_lock = threading.Lock()
_silero_load_attempted = False
_silero_model_loader: Optional[Callable[[], tuple[Callable[[np.ndarray], float], Callable[[], None]]]] = None


def _try_build_silero_loader() -> Optional[
    Callable[[], tuple[Callable[[np.ndarray], float], Callable[[], None]]]
]:
    """Load Silero VAD from local TorchScript path or installed silero_vad package."""
    model_path = settings.REALTIME_VAD_MODEL_PATH
    if model_path and os.path.isfile(model_path):
        import torch

        def _from_jit():
            model = torch.jit.load(model_path, map_location="cpu")
            model.eval()

            def _score(frame: np.ndarray) -> float:
                with torch.inference_mode():
                    tensor = torch.from_numpy(frame).unsqueeze(0)
                    return float(model(tensor, SILERO_SAMPLE_RATE).item())

            def _reset() -> None:
                if hasattr(model, "reset_states"):
                    model.reset_states()

            return _score, _reset

        # Smoke-test once to verify the file is valid.
        _from_jit()
        logger.info("Loaded Silero neural VAD from %s", model_path)
        return _from_jit

    try:
        from silero_vad import load_silero_vad  # type: ignore[import-not-found]
        import torch

        def _from_pkg():
            model = load_silero_vad(onnx=False)
            model.eval()

            def _score(frame: np.ndarray) -> float:
                with torch.inference_mode():
                    tensor = torch.from_numpy(frame).unsqueeze(0)
                    return float(model(tensor, SILERO_SAMPLE_RATE).item())

            def _reset() -> None:
                if hasattr(model, "reset_states"):
                    model.reset_states()

            return _score, _reset

        _from_pkg()
        logger.info("Loaded Silero neural VAD from silero_vad package")
        return _from_pkg
    except Exception:
        return None


def _get_silero_loader() -> Optional[
    Callable[[], tuple[Callable[[np.ndarray], float], Callable[[], None]]]
]:
    global _silero_load_attempted, _silero_model_loader
    with _silero_factory_lock:
        if not _silero_load_attempted:
            _silero_load_attempted = True
            try:
                _silero_model_loader = _try_build_silero_loader()
            except Exception as exc:
                logger.warning("Failed to initialize Silero VAD: %s", exc)
                _silero_model_loader = None
        return _silero_model_loader


def create_vad_detector(
    *,
    mode: Optional[str] = None,
    threshold: Optional[float] = None,
    min_silence_ms: Optional[int] = None,
) -> SpeechBoundaryDetector:
    """Create a per-session VAD detector based on configured mode."""
    selected = (mode or settings.REALTIME_VAD_MODE).strip().lower()
    thresh = threshold if threshold is not None else settings.REALTIME_VAD_THRESHOLD
    silence_ms = (
        min_silence_ms
        if min_silence_ms is not None
        else settings.REALTIME_VAD_MIN_SILENCE_MS
    )

    if selected == "rms":
        return RMSVADBackend(min_silence_ms=silence_ms)

    loader = _get_silero_loader()
    if loader is not None:
        scorer, reset_fn = loader()
        return NeuralFrameVAD(
            scorer,
            reset_scorer=reset_fn,
            threshold=thresh,
            min_silence_ms=silence_ms,
        )

    if selected == "silero":
        raise RuntimeError(
            f"REALTIME_VAD_MODE=silero requested, but Silero VAD model was not found at "
            f"{settings.REALTIME_VAD_MODEL_PATH} and silero_vad package is not installed"
        )

    return RMSVADBackend(min_silence_ms=silence_ms)
