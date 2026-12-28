"""Live speaker labels: Nemotron streams beside R2T2 and labels whole utterances.

R2T2 deltas carry no word times, so labels attach to pause-bounded utterances,
never to the newest text. Labels follow text by about Nemotron's 1.04 s buffer.
"""

import asyncio
import logging
from collections import deque

import numpy as np
import torch

from app.utils.diarization_audio import level_audio_for_diarization
from app.utils.speaker_diarizer import SpeakerDiarizer, get_speaker_diarizer

from .protocol import MAX_SECONDS, SAMPLE_RATE

logger = logging.getLogger(__name__)

FRAME_SAMPLES = SAMPLE_RATE // 100  # Nemotron emits one logit frame per 10 ms.


class SpeakerStream:
    """Nemotron streaming state for one connection.

    Every closed utterance gets exactly one label, `None` when unknown or when
    diarization failed; a Nemotron failure never ends the transcription.
    """

    def __init__(self, *, max_speakers: int | None = None) -> None:
        self.model = self.processor = None
        self.max_speakers = max_speakers
        try:
            self.model, self.processor = get_speaker_diarizer().streaming_parts()
        except Exception:
            logger.exception("Realtime speaker diarization is unavailable")
        self.audio = np.empty(0, dtype=np.float32)
        self.offset = 0  # Absolute sample of self.audio[0].
        self.samples = 0
        self.frames = 0
        # Rolling window of speaker sigmoid probabilities (float16) so quiet/far-field
        # speakers below the hard 0.5 cutoff can still be recovered per utterance.
        self._activity = np.empty((0, SpeakerDiarizer.MAX_SPEAKERS), dtype=np.float16)
        self._activity_start_frame = 0
        self.cache = None
        self.ended = False
        self.finished = self.model is None
        self.pending: deque[tuple[int, int, int]] = deque()
        self.labels: dict[int, str] = {}

    def feed(self, pcm: bytes) -> None:
        if not self.finished:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            self.audio = np.concatenate([self.audio, audio])
            self.samples += len(audio)

    def utterance(self, index: int, start_ms: int, end_ms: int) -> None:
        self.pending.append((index, start_ms * 16, end_ms * 16))

    async def advance(self) -> list[dict]:
        """Run every complete chunk, then return labels whose audio is covered.

        Only the audio task calls this, then one final call after the upstream
        `done`; `done` follows `end`, which the audio task sends after its last call.
        """
        try:
            while (chunk := self._next_chunk()) is not None:
                active, self.cache = await asyncio.to_thread(self._infer, *chunk)
                self._accept(active, last=chunk[2])
        except Exception:
            logger.exception("Realtime speaker diarization failed; labels are unknown")
            self.finished, self.model = True, None
        return self.ready()

    def ready(self) -> list[dict]:
        """Pop labels whose audio Nemotron already covers; runs no inference."""
        events = []
        while self.pending and (
            self.finished or self.frames * FRAME_SAMPLES >= self.pending[0][2]
        ):
            index, start, end = self.pending.popleft()
            events.append({"utterance": index, "speaker": self._label(start, end)})
        self._trim_activity()
        return events

    def _trim_activity(self) -> None:
        """Discard frames earlier than the oldest pending utterance to bound memory."""
        if self.pending:
            keep_from = min(item[1] // FRAME_SAMPLES for item in self.pending)
        else:
            # Keep a small 10s tail so utterances arriving shortly after audio still match.
            keep_from = max(self._activity_start_frame, self.frames - 1000)
        drop = keep_from - self._activity_start_frame
        if drop > 500:
            self._activity = self._activity[drop:]
            self._activity_start_frame += drop

    def _next_chunk(self):
        if self.finished:
            return None
        first = self.frames == 0
        start = 0 if first else self.processor.audio_chunk_start(self.frames)
        size = (
            self.processor.num_samples_first_audio_chunk
            if first
            else self.processor.num_samples_per_audio_chunk
        )
        last = start + size > self.samples
        if last and not self.ended:
            return None
        chunk = self.audio[start - self.offset :]
        if last and len(chunk) < self.processor.feature_extractor.win_length:
            self.finished = True  # Shorter than one analysis window.
            return None
        return (chunk if last else chunk[:size]).copy(), first, last

    def _infer(self, audio, first, last):
        leveled = level_audio_for_diarization(audio, SAMPLE_RATE)
        inputs = self.processor(
            leveled,
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=first,
            is_last_audio_chunk=last,
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            output = self.model(**inputs, speaker_cache=self.cache)
            probs = output.logits[0].sigmoid().to(torch.float16).cpu().numpy()
        return probs, output.speaker_cache

    def _accept(self, probs, last) -> None:
        probs_f16 = np.asarray(probs, dtype=np.float16)
        if len(probs_f16):
            self._activity = (
                np.concatenate([self._activity, probs_f16], axis=0)
                if len(self._activity)
                else probs_f16
            )
            self.frames += len(probs_f16)
        self.finished = last
        keep = self.processor.audio_chunk_start(self.frames)
        if keep > self.offset:
            self.audio = self.audio[keep - self.offset :]
            self.offset = keep

    def _label(self, start: int, end: int) -> str | None:
        if self.model is None:
            return None
        # Exclude trailing VAD silence tail (<= 300ms) so quiet pause frames don't dilute votes.
        eff_end = (
            end - min(int(0.30 * SAMPLE_RATE), (end - start) // 3)
            if (end - start) > int(0.64 * SAMPLE_RATE)
            else end
        )
        rel_start = max(0, start // FRAME_SAMPLES - self._activity_start_frame)
        rel_end = max(rel_start, eff_end // FRAME_SAMPLES - self._activity_start_frame)
        win = self._activity[rel_start:rel_end]
        if len(win) == 0:
            return None

        allowed = (
            sorted(self.labels.keys())
            if (self.max_speakers is not None and len(self.labels) >= self.max_speakers)
            else list(range(win.shape[1]))
        )
        confident = (win >= 0.5).sum(axis=0)
        best_col = max(allowed, key=lambda c: int(confident[c]))
        if int(confident[best_col]) >= max(1, int(len(win) * 0.05)):
            # Guard against minting phantom 说话人3+ from a few spurious cross-talk frames.
            if best_col not in self.labels and len(self.labels) >= 2:
                if int(confident[best_col]) < max(8, int(len(win) * 0.15)):
                    win_mean = win.astype(np.float32).mean(axis=0)
                    est_col = max(self.labels.keys(), key=lambda c: float(win_mean[c]))
                    if float(win_mean[est_col]) >= 0.15:
                        return self.labels[est_col]
            return self.labels.setdefault(best_col, f"说话人{len(self.labels) + 1}")

        # Soft-speaker recovery [0.20, 0.50): assign to already-established speakers only when known,
        # never minting a phantom new speaker from low confidence.
        win_f32 = win.astype(np.float32)
        if self.labels:
            est_cols = sorted(self.labels.keys())
            sub = win_f32[:, est_cols]
            valid_soft = sub.max(axis=1) >= 0.20
            min_soft_frames = max(1, min(3, len(win)), int(len(win) * 0.10))
            if int(valid_soft.sum()) < min_soft_frames:
                return None
            pick = est_cols[int(sub[valid_soft].sum(axis=0).argmax())]
            return self.labels[pick]

        top1 = win_f32.max(axis=1)
        top2 = np.partition(win_f32, -2, axis=1)[:, -2]
        valid = (top1 >= 0.20) & ((top1 - top2) >= 0.08)
        min_soft_frames = max(1, min(3, len(win)), int(len(win) * 0.10))
        if int(valid.sum()) < min_soft_frames:
            return None
        column = int(win_f32[valid].sum(axis=0).argmax())
        return self.labels.setdefault(column, f"说话人{len(self.labels) + 1}")
