"""Stage 4 tests: Composable realtime & offline (sync + async) ASR + Translation + TTS pipelines."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.pipeline import router as pipeline_router
from app.api.v1.realtime import router as realtime_router
from app.services.asr.engines import ASRFullResult, ASRSegmentResult
from app.services.jobs import AsyncJobManager, reset_job_manager_for_tests
from app.services.translation import (
    TranslationRequest,
    TranslationResult,
    TranslationService,
    reset_translation_service_for_tests,
)
from app.services.tts import TTSService, reset_tts_service_for_tests
from app.services.voices import VoiceService, reset_voice_service_for_tests


def _make_wav(path: Path, seconds: float = 1.5, sr: int = 16000) -> Path:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    wave_data = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(path), wave_data, sr, subtype="PCM_16")
    return path


class FakeMTProvider:
    @property
    def is_configured(self) -> bool:
        return True

    async def translate(self, req: TranslationRequest) -> TranslationResult:
        src = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in req.text) else "en"
        tgt = "en" if src == "zh" else "zh"
        return TranslationResult(
            source_text=req.text,
            translated_text=f"[{tgt}] {req.text}",
            source_lang=src,
            target_lang=tgt,
            model="fake-qwen4",
            latency_ms=5.0,
        )

    async def translate_stream(self, req: TranslationRequest) -> AsyncIterator[str]:
        yield f"[en] {req.text}"

    async def complete_json(self, **kwargs):
        return {}


class FakeTTSClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def health(self) -> dict:
        return {"ready": True, "configured": True}

    async def stream_pcm(
        self,
        *,
        text: str,
        prompt_wav_path: str,
        prompt_text: str = "",
        instruct: str = "",
        speed: float = 1.0,
        stream: bool = True,
    ) -> tuple[int, AsyncIterator[bytes]]:
        self.calls.append(
            {
                "text": text,
                "prompt_wav_path": prompt_wav_path,
                "instruct": instruct,
                "speed": speed,
            }
        )
        chunk = (np.ones(1200, dtype="<i2") * 100).tobytes()

        async def _gen() -> AsyncIterator[bytes]:
            yield chunk
            yield chunk

        return 24000, _gen()


class FakeOfflineASRService:
    async def start_transcription(self, **kwargs) -> asyncio.Task[ASRFullResult]:
        async def _run() -> ASRFullResult:
            return ASRFullResult(
                text="报告警官，我明白了。\n我会按时完成任务。",
                segments=[
                    ASRSegmentResult(
                        text="报告警官，我明白了。",
                        start_time=0.0,
                        end_time=2.5,
                        speaker_id="说话人1",
                    ),
                    ASRSegmentResult(
                        text="我会按时完成任务。",
                        start_time=2.6,
                        end_time=5.0,
                        speaker_id="说话人1",
                    ),
                ],
                duration=5.0,
            )

        return asyncio.create_task(_run())


def test_offline_pipeline_all_four_combinations(tmp_path: Path):
    audio_wav = _make_wav(tmp_path / "input.wav")
    ref_wav = _make_wav(tmp_path / "ref.wav", sr=24000)

    mt_svc = TranslationService(provider=FakeMTProvider())
    fake_tts_client = FakeTTSClient()
    tts_svc = TTSService(client=fake_tts_client)  # type: ignore[arg-type]
    voice_svc = VoiceService(
        db_path=str(tmp_path / "voices.db"),
        storage_dir=str(tmp_path / "voices"),
        transcribe_clip_fn=lambda p: "参考音频。",
    )
    voice = asyncio.run(
        voice_svc.register_voice(
            name="罪犯音色1", role="inmate", source_path=str(ref_wav), prompt_text="测试"
        )
    )

    reset_translation_service_for_tests(mt_svc)
    reset_tts_service_for_tests(tts_svc)
    reset_voice_service_for_tests(voice_svc)

    app = FastAPI()
    app.include_router(pipeline_router)

    try:
        with (
            patch(
                "app.api.v1.pipeline.get_offline_transcription_service",
                return_value=FakeOfflineASRService(),
            ),
            TestClient(app) as client,
        ):
            # 1) ASR only
            with open(audio_wav, "rb") as f:
                r1 = client.post(
                    "/v1/pipeline/offline",
                    data={"enable_translation": "false", "enable_tts": "false"},
                    files={"file": ("input.wav", f, "audio/wav")},
                )
            assert r1.status_code == 200
            d1 = r1.json()
            assert "报告警官" in d1["asr"]["text"]
            assert d1["translation"]["enabled"] is False
            assert d1["tts"]["enabled"] is False

            # 2) ASR + Translation (bilingual segments)
            with open(audio_wav, "rb") as f:
                r2 = client.post(
                    "/v1/pipeline/offline",
                    data={
                        "enable_translation": "true",
                        "translation_direction": "zh2en",
                        "enable_tts": "false",
                    },
                    files={"file": ("input.wav", f, "audio/wav")},
                )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["translation"]["enabled"] is True
            assert len(d2["translation"]["segments"]) == 2
            assert d2["translation"]["segments"][0]["translated_text"].startswith("[en]")
            assert d2["tts"]["enabled"] is False

            # 3) ASR + TTS (no translation, direct audio stream return_mode=audio)
            with open(audio_wav, "rb") as f:
                r3 = client.post(
                    "/v1/pipeline/offline",
                    data={
                        "enable_translation": "false",
                        "enable_tts": "true",
                        "tts_voice": voice.voice_id,
                        "tts_instruct": "语气平稳",
                        "return_mode": "audio",
                    },
                    files={"file": ("input.wav", f, "audio/wav")},
                )
            assert r3.status_code == 200
            assert r3.headers["content-type"].startswith("audio/wav")
            assert r3.content[:4] == b"RIFF"
            assert "报告警官" in fake_tts_client.calls[-1]["text"]

            # 4) ASR + Translation + TTS (auto tts_source synthesizes translated text + base64 JSON)
            with open(audio_wav, "rb") as f, open(ref_wav, "rb") as pf:
                r4 = client.post(
                    "/v1/pipeline/offline",
                    data={
                        "enable_translation": "true",
                        "translation_direction": "zh2en",
                        "enable_tts": "true",
                        "tts_source": "auto",
                        "tts_instruct": "自然对话语气",
                        "return_mode": "json",
                    },
                    files={
                        "file": ("input.wav", f, "audio/wav"),
                        "tts_prompt_audio": ("ref.wav", pf, "audio/wav"),
                    },
                )
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["translation"]["enabled"] is True
            assert d4["tts"]["enabled"] is True
            assert d4["tts"]["source"] == "translated"
            assert d4["tts"]["voice"] == "custom_upload"
            assert d4["tts"]["text"].startswith("[en]")
            decoded_wav = base64.b64decode(d4["tts"]["audio_base64"])
            assert decoded_wav[:4] == b"RIFF"
    finally:
        reset_translation_service_for_tests(None)
        reset_tts_service_for_tests(None)
        reset_voice_service_for_tests(None)


def test_async_pipeline_job_lifecycle_and_audio_download(tmp_path: Path):
    audio_wav = _make_wav(tmp_path / "long.wav")
    ref_wav = _make_wav(tmp_path / "ref.wav", sr=24000)

    mt_svc = TranslationService(provider=FakeMTProvider())
    tts_svc = TTSService(client=FakeTTSClient())  # type: ignore[arg-type]
    voice_svc = VoiceService(
        db_path=str(tmp_path / "voices.db"),
        storage_dir=str(tmp_path / "voices"),
        transcribe_clip_fn=lambda p: "参考",
    )
    voice = asyncio.run(
        voice_svc.register_voice(
            name="异步音色", role="inmate", source_path=str(ref_wav), prompt_text="参考"
        )
    )
    job_mgr = AsyncJobManager(
        db_path=str(tmp_path / "jobs.db"),
        storage_dir=str(tmp_path / "job_files"),
        max_workers=1,
    )

    reset_translation_service_for_tests(mt_svc)
    reset_tts_service_for_tests(tts_svc)
    reset_voice_service_for_tests(voice_svc)
    reset_job_manager_for_tests(job_mgr)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await job_mgr.start()
        try:
            yield
        finally:
            await job_mgr.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(pipeline_router)

    try:
        with (
            patch(
                "app.services.jobs.manager.get_offline_transcription_service",
                return_value=FakeOfflineASRService(),
            ),
            TestClient(app) as client,
        ):
            with open(audio_wav, "rb") as f:
                sub = client.post(
                    "/v1/pipeline/jobs",
                    data={
                        "enable_translation": "true",
                        "translation_direction": "zh2en",
                        "enable_tts": "true",
                        "tts_voice": voice.voice_id,
                        "tts_response_format": "wav",
                    },
                    files={"file": ("long.wav", f, "audio/wav")},
                )
            assert sub.status_code == 202
            job_id = sub.json()["job_id"]

            # Poll until completed
            deadline = time.time() + 5.0
            body = None
            while time.time() < deadline:
                resp = client.get(f"/v1/pipeline/jobs/{job_id}")
                assert resp.status_code == 200
                body = resp.json()
                if body["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)

            assert body is not None
            assert body["status"] == "completed", body
            res = body["result"]
            assert res["translation"]["enabled"] is True
            assert res["tts"]["enabled"] is True
            assert res["tts"]["audio_url"] == f"/v1/pipeline/jobs/{job_id}/audio"
            assert "audio_base64" not in res["tts"]

            audio_resp = client.get(res["tts"]["audio_url"])
            assert audio_resp.status_code == 200
            assert audio_resp.headers["content-type"].startswith("audio/wav")
            assert audio_resp.content[:4] == b"RIFF"

            del_resp = client.delete(f"/v1/pipeline/jobs/{job_id}")
            assert del_resp.status_code == 200
            assert client.get(f"/v1/pipeline/jobs/{job_id}/audio").status_code == 404
    finally:
        reset_job_manager_for_tests(None)
        reset_translation_service_for_tests(None)
        reset_tts_service_for_tests(None)
        reset_voice_service_for_tests(None)


def test_realtime_composable_stream_with_translation_and_tts(tmp_path: Path):
    ref_wav = _make_wav(tmp_path / "ref.wav", sr=24000)
    mt_svc = TranslationService(provider=FakeMTProvider())
    fake_tts_client = FakeTTSClient()
    tts_svc = TTSService(client=fake_tts_client)  # type: ignore[arg-type]
    voice_svc = VoiceService(
        db_path=str(tmp_path / "voices.db"),
        storage_dir=str(tmp_path / "voices"),
        transcribe_clip_fn=lambda p: "参考",
    )
    voice = asyncio.run(
        voice_svc.register_voice(
            name="实时同传音色", role="inmate", source_path=str(ref_wav), prompt_text="参考"
        )
    )

    reset_translation_service_for_tests(mt_svc)
    reset_tts_service_for_tests(tts_svc)
    reset_voice_service_for_tests(voice_svc)

    class FakeUpstream:
        def __init__(self) -> None:
            self.events = [
                {
                    "delta": "你好世界",
                    "audio_ms": 640,
                    "inference_ms": 12.0,
                    "utterance": 0,
                    "utterance_end": True,
                    "language": "zh",
                    "done": False,
                },
                {
                    "delta": "",
                    "audio_ms": 960,
                    "inference_ms": 5.0,
                    "utterance": 0,
                    "utterance_end": True,
                    "language": "zh",
                    "done": True,
                    "text": "你好世界",
                },
            ]
            self.ended = asyncio.Event()

        async def send(self, payload) -> None:
            if payload == "end":
                self.ended.set()

        async def next_event(self) -> dict:
            await self.ended.wait()
            if self.events:
                return self.events.pop(0)
            await asyncio.sleep(10)
            return {}

    @asynccontextmanager
    async def fake_open_stream(config):
        up = FakeUpstream()
        yield up, {"ready": True, "max_session_seconds": 3600}

    async def fake_receive_event(upstream):
        return await upstream.next_event()

    class DummySpeakers:
        model = None
        ended = False

        def feed(self, data):
            pass

        def utterance(self, idx, start, end):
            pass

        async def advance(self):
            return []

        def ready(self):
            return []

    app = FastAPI()
    app.include_router(realtime_router)

    try:
        with (
            patch("app.services.realtime.gateway.open_stream", side_effect=fake_open_stream),
            patch("app.services.realtime.gateway.receive_event", side_effect=fake_receive_event),
            patch("app.services.realtime.gateway.SpeakerStream", return_value=DummySpeakers()),
            TestClient(app) as client,
        ):
            # Case A: ASR + Translation + TTS over /v1/pipeline/stream
            with client.websocket_connect("/v1/pipeline/stream") as ws:
                ws.send_json(
                    {
                        "context": "测试",
                        "translation": {"enabled": True, "direction": "zh2en"},
                        "tts": {
                            "enabled": True,
                            "source": "auto",
                            "voice": voice.voice_id,
                            "instruct": "语气自然",
                            "format": "pcm",
                        },
                    }
                )
                ready = ws.receive_json()
                assert ready["ready"] is True
                assert ready["translation"] is True
                assert ready["tts"] is True
                assert ready["tts_voice"] == voice.voice_id

                ws.send_bytes(b"\x00\x00" * 1600)
                ws.send_text("end")

                received = []
                while True:
                    ev = ws.receive_json()
                    received.append(ev)
                    if ev.get("done"):
                        break

                types = [e.get("type") for e in received if "type" in e]
                assert "translation_final" in types
                assert "tts_start" in types
                assert "tts_audio" in types
                assert "tts_end" in types
                # Verify TTS audio arrived strictly before done
                assert received[-1]["done"] is True
                tts_start = [e for e in received if e.get("type") == "tts_start"][0]
                assert tts_start["text"].startswith("[en]")

            # Case B: ASR + TTS only (no translation, WAV format)
            with client.websocket_connect("/v1/pipeline/stream") as ws:
                ws.send_json(
                    {
                        "tts": {
                            "enabled": True,
                            "source": "auto",
                            "voice": voice.voice_id,
                            "format": "wav",
                        }
                    }
                )
                ready = ws.receive_json()
                assert ready["translation"] is False
                assert ready["tts"] is True
                ws.send_bytes(b"\x00\x00" * 1600)
                ws.send_text("end")

                received = []
                while True:
                    ev = ws.receive_json()
                    received.append(ev)
                    if ev.get("done"):
                        break

                tts_audio = [e for e in received if e.get("type") == "tts_audio"][0]
                assert tts_audio["format"] == "wav"
                assert base64.b64decode(tts_audio["audio_base64"])[:4] == b"RIFF"
                tts_start = [e for e in received if e.get("type") == "tts_start"][0]
                assert tts_start["text"] == "你好世界"
    finally:
        reset_translation_service_for_tests(None)
        reset_tts_service_for_tests(None)
        reset_voice_service_for_tests(None)
