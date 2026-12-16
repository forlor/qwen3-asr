"""Phase 3 tests: Neural VAD, language header parsing, server_vad auto-commit, rolling speaker buffer, unlimited sessions."""

from __future__ import annotations

import base64
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.realtime import router
from app.core.config import settings
from app.services.realtime.engine import Model, Session, parse_header_language
from app.services.realtime.openai_protocol import TranscriptionSessionConfig
from app.services.realtime.speakers import SpeakerStream
from app.services.realtime.vad import NeuralFrameVAD
from tests.test_openai_realtime import COMPLETED, DELTA, FakeUpstream


class Phase3RealtimeTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_header_language(self) -> None:
        self.assertEqual(parse_header_language("language Chinese<asr_text>"), "zh")
        self.assertEqual(parse_header_language("language English<asr_text>"), "en")
        self.assertEqual(parse_header_language("language Japanese<asr_text>"), "ja")
        self.assertIsNone(parse_header_language("language None<asr_text>"))
        self.assertIsNone(parse_header_language(""))

    async def test_neural_vad_ends_utterance_even_with_background_noise(self) -> None:
        """Even when background noise has RMS > 0.004, neural VAD detects non-speech pause."""
        # Frame scorer returns 0.9 for high-amplitude speech (peak > 0.3) and 0.05 for noisy background (peak ~0.05).
        scorer = lambda frame: 0.9 if float(np.max(np.abs(frame))) > 0.3 else 0.05
        vad = NeuralFrameVAD(scorer, threshold=0.5, min_silence_ms=320)

        model = Model.__new__(Model)
        model.sampling = {128: object()}

        async def generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="language Chinese<asr_text>你好世界。", finish_reason="stop"
                    )
                ]
            )

        model.engine = SimpleNamespace(generate=generate, abort=AsyncMock())
        session = Session("prompt", chunk_samples=10240, vad=vad)

        # Speech burst (peak 0.5)
        speech = np.full(5120, 0.5, dtype=np.float32)
        self.assertEqual(await model.push(session, speech), "")
        self.assertTrue(session.has_speech)

        # Noisy silence (RMS = 0.05 >> 0.004, old RMS detector would NEVER trigger!)
        noisy_pause = np.full(2560, 0.05, dtype=np.float32)
        self.assertEqual(await model.push(session, noisy_pause), "")
        flushed = await model.push(session, noisy_pause)
        self.assertEqual(flushed, "你好世界。")
        self.assertEqual(session.utterance, 1)
        self.assertEqual(session.size, 0)

    async def test_language_is_extracted_from_r2t2_header(self) -> None:
        model = Model.__new__(Model)
        model.tokenizer = SimpleNamespace(
            encode=lambda s, **_: list(s), decode=lambda ids: "".join(ids)
        )
        model.sampling = {n: n for n in range(4, 129)}

        async def generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="language English<asr_text>Hello world|",
                        finish_reason="stop",
                    )
                ]
            )

        model.engine = SimpleNamespace(generate=generate, abort=AsyncMock())
        session = Session("prompt")
        await model.push(session, np.full(5120, 0.1, dtype=np.float32))
        self.assertEqual(session.language, "en")

    def test_openai_realtime_server_vad_auto_commits(self) -> None:
        config = TranscriptionSessionConfig().update(
            {
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "silence_duration_ms": 200,
                        },
                    }
                }
            }
        )
        self.assertEqual(config.audio.input.turn_detection.type, "server_vad")

        upstreams = []

        @asynccontextmanager
        async def open_stream(cfg):
            upstream = FakeUpstream(cfg.context)
            upstreams.append(upstream)
            try:
                yield upstream, {"max_session_seconds": 0}
            finally:
                upstream.closed = True

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)

        with (
            patch.object(settings, "API_KEY", None),
            patch.object(settings, "REALTIME_MAX_SESSION_SECONDS", 0),
            patch.object(settings, "REALTIME_VAD_MODE", "rms"),
            patch(
                "app.services.realtime.openai_gateway.get_capabilities",
                new_callable=AsyncMock,
                return_value={"max_session_seconds": 0},
            ),
            patch("app.services.realtime.openai_gateway.open_stream", open_stream),
        ):
            with client.websocket_connect("/v1/realtime?intent=transcription") as ws:
                self.assertEqual(ws.receive_json()["type"], "session.created")
                ws.send_json(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "transcription",
                            "audio": {
                                "input": {
                                    "format": {"type": "audio/pcm", "rate": 16000},
                                    "turn_detection": {
                                        "type": "server_vad",
                                        "threshold": 0.5,
                                        "silence_duration_ms": 200,
                                    },
                                }
                            },
                        },
                    }
                )
                self.assertEqual(ws.receive_json()["type"], "session.updated")

                # Send loud speech (200 ms) then silence (300 ms) -> server_vad auto-commits without manual commit!
                speech_pcm = np.full(3200, 12000, dtype="<i2").tobytes()
                silence_pcm = np.zeros(4800, dtype="<i2").tobytes()
                ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(speech_pcm).decode(),
                    }
                )
                ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(silence_pcm).decode(),
                    }
                )
                seen_types = []
                while True:
                    ev = ws.receive_json()
                    seen_types.append(ev["type"])
                    if ev["type"] == "conversation.item.done":
                        break
                self.assertIn("input_audio_buffer.speech_started", seen_types)
                self.assertIn("input_audio_buffer.speech_stopped", seen_types)
                self.assertIn("input_audio_buffer.committed", seen_types)
                self.assertIn(DELTA, seen_types)
                self.assertIn(COMPLETED, seen_types)

        self.assertEqual(len(upstreams), 1)
        self.assertTrue(upstreams[0].closed)

    async def test_speaker_stream_rolling_activity_trims_old_frames(self) -> None:
        class _FakeProc:
            num_samples_first_audio_chunk = 1600
            num_samples_per_audio_chunk = 1600
            feature_extractor = SimpleNamespace(win_length=400)

            def audio_chunk_start(self, frame):
                return frame * 160

            def __call__(self, audio, **_):
                frames = len(audio) // 160
                logits = torch.full((1, frames, 8), -9.0)
                logits[0, :, 0] = 9.0
                return SimpleNamespace(to=lambda *a, **k: {"logits": logits})

        class _FakeModel:
            device, dtype = "cpu", torch.float32

            def __call__(self, logits, speaker_cache):
                return SimpleNamespace(logits=logits, speaker_cache=1)

        diarizer = SimpleNamespace(streaming_parts=lambda: (_FakeModel(), _FakeProc()))
        with patch(
            "app.services.realtime.speakers.get_speaker_diarizer",
            return_value=diarizer,
        ):
            stream = SpeakerStream()

        # Feed 25 seconds of audio and resolve utterances along the way; rolling buffer stays trimmed!
        for sec in range(25):
            stream.feed(np.full(16000, 1000, dtype="<i2").tobytes())
            stream.utterance(sec, sec * 1000, (sec + 1) * 1000)
            labels = await stream.advance()
            self.assertEqual(labels, [{"utterance": sec, "speaker": "说话人1"}])

        self.assertEqual(stream.frames, 2500)
        self.assertGreater(stream._activity_start_frame, 0)
        self.assertLessEqual(len(stream._activity), 1500)


if __name__ == "__main__":
    unittest.main()
