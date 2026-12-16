"""Independent offline recognition through the shared R2T2 inference service."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from app.core.config import settings
from app.core.device import detect_device
from app.services.realtime.client import transcribe_segment
from app.services.realtime.protocol import MODEL_ID, OFFLINE_CONCURRENCY

from .engines import ASRFullResult, ASRSegmentResult, WordToken
from .forced_aligner import ForcedAligner, _load_audio
from .long_audio import prepare_long_audio
from .punctuation import restore_punctuation
from .rust_backend import RustForcedAligner
from .uniform_alignment import uniform_word_timestamps

if TYPE_CHECKING:
    from app.utils.audio_splitter import AudioSegment

# Share R2T2's offline concurrency budget across concurrent offline requests
# so overlapping requests never exceed OFFLINE_CONCURRENCY and trigger HTTP 503.
_SEGMENT_SEMAPHORE = threading.BoundedSemaphore(max(1, OFFLINE_CONCURRENCY))


class R2T2Engine:
    def __init__(
        self,
        forced_aligner_path: str = "Qwen/Qwen3-ForcedAligner-0.6B",
    ) -> None:
        self.device = detect_device(settings.DEVICE)
        self.model_id = MODEL_ID
        self.aligner = (
            None
            if settings.ALIGNMENT_MODE == "uniform"
            else (
                RustForcedAligner(forced_aligner_path)
                if self.device == "cpu"
                else ForcedAligner(forced_aligner_path)
            )
        )

    def close(self) -> None:
        if self.device == "cpu" and self.aligner is not None:
            self.aligner.close()

    def transcribe_segments(
        self,
        segments: Sequence[AudioSegment],
        hotwords: str = "",
        sample_rate: int = 16000,
        word_timestamps: bool = False,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> list[ASRSegmentResult]:
        for segment in segments:
            if not segment.temp_file or not Path(segment.temp_file).is_file():
                raise FileNotFoundError(f"Missing audio segment: {segment.temp_file}")

        total = len(segments)
        retained_audios: list[np.ndarray | None] = [None] * total
        completed_count = 0
        progress_lock = threading.Lock()

        def _recognize_one(index_and_segment: tuple[int, AudioSegment]) -> str:
            nonlocal completed_count
            index, segment = index_and_segment
            with _SEGMENT_SEMAPHORE:
                audio = (
                    segment.audio_data
                    if segment.audio_data is not None
                    else _load_audio(segment.temp_file)
                )
                text = transcribe_segment(audio, hotwords)
                if word_timestamps:
                    retained_audios[index] = audio
            if progress_callback is not None:
                with progress_lock:
                    completed_count += 1
                    progress_callback("recognizing", completed_count, total)
            return text

        # The engine batches concurrent segments while sharing the global slot semaphore.
        pool = ThreadPoolExecutor(max(1, OFFLINE_CONCURRENCY))
        try:
            texts = list(pool.map(_recognize_one, enumerate(segments)))
        finally:
            pool.shutdown(cancel_futures=True)

        if progress_callback is not None:
            progress_callback("punctuating", 0, 1)
        texts = restore_punctuation(texts)
        if progress_callback is not None:
            progress_callback("punctuating", 1, 1)

        results = []
        for index, (segment, text) in enumerate(zip(segments, texts)):
            audio = retained_audios[index]
            retained_audios[index] = None
            words = None
            if word_timestamps:
                if audio is None:
                    audio = (
                        segment.audio_data
                        if segment.audio_data is not None
                        else _load_audio(segment.temp_file)
                    )
                if self.aligner is None:
                    words = uniform_word_timestamps(text, len(audio) / 16000)
                else:
                    aligned = self.aligner.align_transcript(
                        audio_path=segment.temp_file, text=text, audio=audio
                    )
                    words = [
                        WordToken(
                            text=str(item["text"]),
                            start_time=round(float(item["start_ms"]) / 1000.0, 3),
                            end_time=round(float(item["end_ms"]) / 1000.0, 3),
                        )
                        for item in aligned
                    ]
                if progress_callback is not None:
                    progress_callback("aligning", index + 1, total)
            results.append(
                ASRSegmentResult(
                    text=text,
                    start_time=segment.start_sec,
                    end_time=segment.end_sec,
                    word_tokens=words or None,
                )
            )
        return results

    def transcribe_long_audio(
        self,
        audio_path: str,
        hotwords: str = "",
        sample_rate: int = 16000,
        enable_speaker_diarization: bool = True,
        word_timestamps: bool = False,
        timestamp_scale: float = 1.0,
        task_id: str | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> ASRFullResult:
        if progress_callback is not None:
            progress_callback("preparing", 0, 1)
        with prepare_long_audio(
            audio_path,
            enable_speaker_diarization,
            self.model_id,
            task_id,
        ) as audio:
            if progress_callback is not None:
                progress_callback("preparing", 1, 1)
            results = self.transcribe_segments(
                audio.segments,
                hotwords=hotwords,
                sample_rate=sample_rate,
                word_timestamps=word_timestamps or enable_speaker_diarization,
                progress_callback=progress_callback,
            )
            result = audio.finish(
                results,
                timestamp_scale,
                word_timestamps=word_timestamps,
                snap_boundaries=(self.aligner is None),
            )
            if word_timestamps or enable_speaker_diarization:
                result.word_timestamp_method = (
                    "uniform_fallback" if self.aligner is None else "forced_alignment"
                )
            return result
