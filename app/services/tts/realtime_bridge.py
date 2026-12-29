"""Realtime WebSocket bridge that synthesizes finalized ASR or translated utterances via TTS."""

from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterator
from typing import Any, Optional

from .service import TTSService, get_tts_service, pcm16_to_wav_bytes

logger = logging.getLogger(__name__)


class RealtimeTTSBridge:
    """Consumes finalized utterance texts sequentially and yields JSON audio events."""

    def __init__(
        self,
        *,
        voice_id: str,
        prompt_wav_path: str,
        prompt_text: str = "",
        instruct: str = "",
        speed: float = 1.0,
        auto_prosody: bool = False,
        audio_format: str = "pcm",
        service: Optional[TTSService] = None,
    ) -> None:
        self.voice_id = voice_id
        self.prompt_wav_path = prompt_wav_path
        self.prompt_text = prompt_text
        self.instruct = instruct
        self.speed = speed
        self.auto_prosody = auto_prosody
        self.audio_format = (audio_format or "pcm").strip().lower()
        self._service = service if service is not None else get_tts_service()

    async def synthesize_utterance(
        self, utterance: int, text: str
    ) -> AsyncIterator[dict[str, Any]]:
        cleaned = (text or "").strip()
        if not cleaned:
            return

        try:
            sample_rate, pcm_iter = await self._service.stream_pcm(
                text=cleaned,
                prompt_wav_path=self.prompt_wav_path,
                prompt_text=self.prompt_text,
                instruct=self.instruct,
                speed=self.speed,
                auto_prosody=self.auto_prosody,
                engine_stream=(self.audio_format != "wav"),
            )
            yield {
                "type": "tts_start",
                "utterance": utterance,
                "text": cleaned,
                "voice": self.voice_id,
                "sample_rate": sample_rate,
                "format": self.audio_format,
            }

            if self.audio_format == "wav":
                pcm_buf = bytearray()
                async for chunk in pcm_iter:
                    if chunk:
                        pcm_buf.extend(chunk)
                pcm_bytes = bytes(pcm_buf)
                wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate)
                yield {
                    "type": "tts_audio",
                    "utterance": utterance,
                    "seq": 0,
                    "sample_rate": sample_rate,
                    "format": "wav",
                    "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                }
                yield {
                    "type": "tts_end",
                    "utterance": utterance,
                    "sample_rate": sample_rate,
                    "format": "wav",
                    "audio_bytes": len(wav_bytes),
                    "duration_ms": round(
                        len(pcm_bytes) / max(1, sample_rate * 2) * 1000.0, 1
                    ),
                }
                return

            seq = 0
            total_pcm = 0
            async for chunk in pcm_iter:
                if not chunk:
                    continue
                total_pcm += len(chunk)
                yield {
                    "type": "tts_audio",
                    "utterance": utterance,
                    "seq": seq,
                    "sample_rate": sample_rate,
                    "format": "pcm",
                    "audio_base64": base64.b64encode(chunk).decode("ascii"),
                }
                seq += 1

            yield {
                "type": "tts_end",
                "utterance": utterance,
                "sample_rate": sample_rate,
                "format": "pcm",
                "audio_bytes": total_pcm,
                "duration_ms": round(
                    total_pcm / max(1, sample_rate * 2) * 1000.0, 1
                ),
            }
        except Exception as exc:
            logger.warning(
                "Realtime TTS synthesis failed for utterance %d: %s", utterance, exc
            )
            yield {
                "type": "tts_error",
                "utterance": utterance,
                "error": str(exc),
            }
