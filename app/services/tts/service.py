"""High-level TTS orchestration: sentence splitting, format encoding (WAV/MP3/PCM), and metrics."""

from __future__ import annotations

import io
import logging
import re
import subprocess
import time
import wave
from collections.abc import AsyncIterator
from typing import Optional

import numpy as np

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException, InvalidParameterException
from app.core.metrics import get_metrics

from .client import TTSClient
from .prosody import annotate_inline_prosody, balance_strong_tags_across_chunks

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n;；])")


def _silence_pcm16(sample_rate: int, duration_ms: float) -> bytes:
    """Generate mono 16-bit LE silence frames for smooth inter-sentence pauses."""
    samples = max(0, int(round(sample_rate * duration_ms / 1000.0)))
    return b"\x00\x00" * samples


def _apply_edge_fade_pcm16(
    pcm: bytes,
    sample_rate: int,
    fade_ms: float = 8.0,
    *,
    fade_in: bool = True,
    fade_out: bool = True,
) -> bytes:
    """Apply short linear fade-in/out on int16 LE PCM to eliminate click/pop artifacts."""
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return b""
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    fade_samples = min(int(round(sample_rate * fade_ms / 1000.0)), len(samples) // 2)
    if fade_samples <= 1:
        return pcm[:usable]
    if fade_in:
        ramp_in = np.linspace(0.0, 1.0, fade_samples, endpoint=False, dtype=np.float32)
        samples[:fade_samples] *= ramp_in
    if fade_out:
        ramp_out = np.linspace(1.0, 0.0, fade_samples, endpoint=True, dtype=np.float32)
        samples[-fade_samples:] *= ramp_out
    return np.clip(np.round(samples), -32768.0, 32767.0).astype("<i2").tobytes()


def _hard_split_clause(text: str, max_chars: int) -> list[str]:
    """Break a punctuation-free span > max_chars, preferring whitespace boundaries."""
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def split_tts_sentences(text: str, max_chars: int = 55) -> list[str]:
    """Split long input text into natural chunks so TTS streaming starts fast."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""
    for part in raw_parts:
        if len(part) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Further break overly long clauses on commas, then hard-split if still too long.
            sub_parts = [s.strip() for s in re.split(r"(?<=[，,])", part) if s.strip()]
            buf = ""
            for sub in sub_parts:
                if len(sub) > max_chars:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    chunks.extend(_hard_split_clause(sub, max_chars))
                    continue
                if len(buf) + len(sub) > max_chars and buf:
                    chunks.append(buf)
                    buf = sub
                else:
                    buf += sub
            if buf:
                chunks.append(buf)
            continue
        if len(current) + len(part) > max_chars and current:
            chunks.append(current)
            current = part
        else:
            current += part
    if current:
        chunks.append(current)
    return balance_strong_tags_across_chunks(chunks)


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def pcm16_to_mp3_bytes(pcm: bytes, sample_rate: int = 24000) -> bytes:
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-f",
                "mp3",
                "-b:a",
                "128k",
                "pipe:1",
            ],
            input=pcm,
            capture_output=True,
            check=True,
        )
        return proc.stdout
    except Exception as exc:
        raise DefaultServerErrorException(f"Failed to encode MP3 audio: {exc}") from exc


def wav_streaming_header(sample_rate: int = 24000) -> bytes:
    """Standard 44-byte RIFF WAV header with unknown/streaming length (0xFFFFFFFF)."""
    import struct

    channels = 1
    bits = 16
    byte_rate = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        0xFFFFFFFF,
    )


class TTSService:
    def __init__(self, client: Optional[TTSClient] = None) -> None:
        self._client = client if client is not None else TTSClient()

    @property
    def is_configured(self) -> bool:
        return self._client.is_configured

    async def health(self) -> dict[str, object]:
        return await self._client.health()

    async def aclose(self) -> None:
        close_fn = getattr(self._client, "aclose", None)
        if callable(close_fn):
            await close_fn()

    async def stream_pcm(
        self,
        *,
        text: str,
        prompt_wav_path: str,
        prompt_text: str = "",
        instruct: str = "",
        speed: float = 1.0,
        auto_prosody: Optional[bool] = None,
        engine_stream: bool = True,
    ) -> tuple[int, AsyncIterator[bytes]]:
        use_auto = (
            settings.TTS_AUTO_PROSODY_DEFAULT
            if auto_prosody is None
            else bool(auto_prosody)
        )
        effective_text = (
            await annotate_inline_prosody(text) if use_auto else text
        )
        sentences = split_tts_sentences(effective_text)
        if not sentences:
            raise InvalidParameterException("TTS input text is empty")

        metrics = get_metrics()
        metrics.tts_request_start()
        started = time.perf_counter()

        # Initiate the first sentence immediately to get the real sample rate.
        try:
            sample_rate, first_iter = await self._client.stream_pcm(
                text=sentences[0],
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
                instruct=instruct,
                speed=speed,
                stream=engine_stream,
            )
        except Exception:
            metrics.tts_request_end(status="error", chars=len(text))
            raise

        async def _collect_faded(seg_iter: AsyncIterator[bytes]) -> bytes:
            buf = bytearray()
            async for chunk in seg_iter:
                if chunk:
                    buf.extend(chunk)
            if not buf:
                return b""
            return _apply_edge_fade_pcm16(bytes(buf), sample_rate, fade_ms=8.0)

        async def _combined() -> AsyncIterator[bytes]:
            ttfa_ms: Optional[float] = None
            ok = False
            try:
                if not engine_stream:
                    first_pcm = await _collect_faded(first_iter)
                    ttfa_ms = (time.perf_counter() - started) * 1000.0
                    emitted_prev = bool(first_pcm)
                    if first_pcm:
                        yield first_pcm
                    for sentence in sentences[1:]:
                        _, seg_iter = await self._client.stream_pcm(
                            text=sentence,
                            prompt_wav_path=prompt_wav_path,
                            prompt_text=prompt_text,
                            instruct=instruct,
                            speed=speed,
                            stream=False,
                        )
                        seg_pcm = await _collect_faded(seg_iter)
                        if seg_pcm:
                            if emitted_prev:
                                yield _silence_pcm16(sample_rate, 120.0)
                            yield seg_pcm
                            emitted_prev = True
                else:
                    emitted_prev = False
                    async for chunk in first_iter:
                        if chunk:
                            if ttfa_ms is None:
                                ttfa_ms = (time.perf_counter() - started) * 1000.0
                            emitted_prev = True
                            yield chunk
                    for sentence in sentences[1:]:
                        _, seg_iter = await self._client.stream_pcm(
                            text=sentence,
                            prompt_wav_path=prompt_wav_path,
                            prompt_text=prompt_text,
                            instruct=instruct,
                            speed=speed,
                            stream=True,
                        )
                        first_seg_chunk = True
                        async for chunk in seg_iter:
                            if not chunk:
                                continue
                            if first_seg_chunk:
                                if emitted_prev:
                                    yield _silence_pcm16(sample_rate, 100.0)
                                chunk = _apply_edge_fade_pcm16(
                                    chunk,
                                    sample_rate,
                                    fade_ms=5.0,
                                    fade_in=True,
                                    fade_out=False,
                                )
                                first_seg_chunk = False
                                emitted_prev = True
                            yield chunk
                ok = True
            finally:
                metrics.tts_request_end(
                    status="success" if ok else "error",
                    ttfa_ms=ttfa_ms,
                    chars=len(text),
                )

        return sample_rate, _combined()

    async def synthesize_bytes(
        self,
        *,
        text: str,
        prompt_wav_path: str,
        prompt_text: str = "",
        instruct: str = "",
        speed: float = 1.0,
        response_format: str = "wav",
        auto_prosody: Optional[bool] = None,
    ) -> tuple[bytes, str, int]:
        fmt = (response_format or "wav").strip().lower()
        if fmt not in {"wav", "mp3", "pcm"}:
            raise InvalidParameterException(
                f"Unsupported response_format: {response_format} (expected wav, mp3, or pcm)"
            )
        sample_rate, stream = await self.stream_pcm(
            text=text,
            prompt_wav_path=prompt_wav_path,
            prompt_text=prompt_text,
            instruct=instruct,
            speed=speed,
            auto_prosody=auto_prosody,
            engine_stream=False,
        )
        pcm_buf = bytearray()
        async for chunk in stream:
            pcm_buf.extend(chunk)
        pcm_bytes = bytes(pcm_buf)
        if fmt == "pcm":
            return pcm_bytes, "audio/pcm", sample_rate
        if fmt == "mp3":
            return pcm16_to_mp3_bytes(pcm_bytes, sample_rate), "audio/mpeg", sample_rate
        return pcm16_to_wav_bytes(pcm_bytes, sample_rate), "audio/wav", sample_rate


_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service


def reset_tts_service_for_tests(service: Optional[TTSService] = None) -> None:
    global _tts_service
    _tts_service = service
