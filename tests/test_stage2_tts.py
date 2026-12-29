"""Stage 2 tests: Fun-CosyVoice3 TTS server, client, service, API routes, and entrypoint."""

from __future__ import annotations

import io
import os
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.tts import router as tts_router
from app.services.tts import (
    TTSService,
    pcm16_to_wav_bytes,
    reset_tts_service_for_tests,
    split_tts_sentences,
    wav_streaming_header,
)
from app.services.tts.server import (
    SynthesizeRequest,
    _format_cosyvoice3_instruct,
    _format_cosyvoice3_prompt_text,
    _tensor_to_pcm16_bytes,
    create_app as create_tts_server_app,
)
from app.services.voices import VoiceService, reset_voice_service_for_tests
from deploy import entrypoint as launcher


def _make_wav_file(path: Path, seconds: float = 2.0, sr: int = 24000) -> Path:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    wave_data = 0.25 * np.sin(2 * np.pi * 220 * t)
    sf.write(str(path), wave_data, sr, subtype="PCM_16")
    return path


class FakeTTSClient:
    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def health(self) -> dict:
        return {"ready": True, "configured": True, "sample_rate": self.sample_rate}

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
        assert os.path.isfile(prompt_wav_path)
        self.calls.append(
            {
                "text": text,
                "prompt_wav_path": prompt_wav_path,
                "prompt_text": prompt_text,
                "instruct": instruct,
                "speed": speed,
                "stream": stream,
            }
        )
        pcm_chunk = (np.zeros(2400, dtype="<i2")).tobytes()

        async def _gen() -> AsyncIterator[bytes]:
            yield pcm_chunk
            yield pcm_chunk

        return self.sample_rate, _gen()


class FakeCosyEngine:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.sample_rate = 24000
        self.ready = False
        self.requests: list[SynthesizeRequest] = []

    def load(self) -> None:
        self.ready = True

    def synthesize_pcm_chunks(self, req: SynthesizeRequest):
        self.requests.append(req)
        yield (np.ones(1200, dtype="<i2") * 500).tobytes()
        yield (np.ones(1200, dtype="<i2") * -500).tobytes()

    def shutdown(self) -> None:
        self.ready = False


def test_cosyvoice3_prompt_and_pcm_helpers():
    assert (
        _format_cosyvoice3_instruct("用四川话说，语气沉稳")
        == "You are a helpful assistant. 用四川话说，语气沉稳<|endofprompt|>"
    )
    assert (
        _format_cosyvoice3_instruct("You are a helpful assistant. 放慢语速<|endofprompt|>")
        == "You are a helpful assistant. 放慢语速<|endofprompt|>"
    )
    assert _format_cosyvoice3_instruct("") == ""
    assert (
        _format_cosyvoice3_prompt_text("报告警官，我叫张三。")
        == "You are a helpful assistant.<|endofprompt|>报告警官，我叫张三。"
    )
    pcm = _tensor_to_pcm16_bytes(np.array([[0.0, 0.5, -1.5, 1.5]], dtype=np.float32))
    samples = np.frombuffer(pcm, dtype="<i2")
    assert samples.tolist() == [0, 16383, -32767, 32767]


def test_sentence_splitter_and_wav_header():
    chunks = split_tts_sentences("第一句话很短。第二句话也不长！第三句在这里？", max_chars=12)
    assert len(chunks) == 3
    assert "".join(chunks) == "第一句话很短。第二句话也不长！第三句在这里？"

    header = wav_streaming_header(24000)
    assert len(header) == 44
    assert header[:4] == b"RIFF"
    assert header[8:12] == b"WAVE"

    wav_bytes = pcm16_to_wav_bytes(b"\x00\x00" * 100, sample_rate=24000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 100


def test_private_tts_server_endpoints(tmp_path: Path):
    prompt_wav = _make_wav_file(tmp_path / "prompt.wav")
    engine_holder: list[FakeCosyEngine] = []

    def _factory(model_dir: str) -> FakeCosyEngine:
        eng = FakeCosyEngine(model_dir)
        engine_holder.append(eng)
        return eng

    app = create_tts_server_app(engine_factory=_factory)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["ready"] is True

        cfg = client.get("/v1/config")
        assert cfg.status_code == 200
        assert cfg.json()["supports_instruct"] is True

        resp = client.post(
            "/v1/synthesize",
            json={
                "text": "你好，这是一段测试语音。",
                "prompt_wav_path": str(prompt_wav),
                "instruct": "语气平和自然",
                "speed": 1.0,
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["X-Audio-Sample-Rate"] == "24000"
        assert len(resp.content) == 4800
        assert engine_holder[0].requests[0].instruct == "语气平和自然"


def test_tts_public_api_speech_clone_and_ws(tmp_path: Path):
    sample_wav = _make_wav_file(tmp_path / "ref.wav")
    voice_svc = VoiceService(
        db_path=str(tmp_path / "voices.db"),
        storage_dir=str(tmp_path / "voices"),
        transcribe_clip_fn=lambda p: "我是测试参考音频。",
    )
    fake_client = FakeTTSClient()
    tts_svc = TTSService(client=fake_client)  # type: ignore[arg-type]

    reset_voice_service_for_tests(voice_svc)
    reset_tts_service_for_tests(tts_svc)

    app = FastAPI()
    app.include_router(tts_router)

    try:
        # Pre-register one voice synchronously via store + file.
        import asyncio

        voice = asyncio.run(
            voice_svc.register_voice(
                name="测试罪犯A",
                role="inmate",
                source_path=str(sample_wav),
                prompt_text="报告警官，我明白了。",
            )
        )

        with TestClient(app) as client:
            # 1) Non-streaming WAV via /v1/audio/speech
            resp = client.post(
                "/v1/audio/speech",
                json={
                    "input": "好的，我一定遵守规定。",
                    "voice": voice.voice_id,
                    "instruct": "语气诚恳、语速稍慢",
                    "response_format": "wav",
                    "stream": False,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("audio/wav")
            assert resp.headers["X-Voice-ID"] == voice.voice_id
            assert resp.content[:4] == b"RIFF"
            assert fake_client.calls[-1]["instruct"] == "语气诚恳、语速稍慢"

            # 2) Streaming PCM via /v1/audio/speech
            resp_stream = client.post(
                "/v1/audio/speech",
                json={
                    "input": "流式输出测试。",
                    "voice": voice.voice_id,
                    "response_format": "pcm",
                    "stream": True,
                },
            )
            assert resp_stream.status_code == 200
            assert resp_stream.headers["content-type"].startswith("audio/pcm")
            assert len(resp_stream.content) == 9600

            # 3) Instant clone via /v1/tts/clone (multipart)
            with open(sample_wav, "rb") as f:
                resp_clone = client.post(
                    "/v1/tts/clone",
                    data={
                        "text": "即时克隆音色测试。",
                        "instruct": "自然对话语气",
                        "response_format": "wav",
                    },
                    files={"prompt_audio": ("ref.wav", f, "audio/wav")},
                )
            assert resp_clone.status_code == 200
            assert resp_clone.content[:4] == b"RIFF"

            # 4) WebSocket streaming TTS /v1/tts/stream
            with client.websocket_connect("/v1/tts/stream") as ws:
                ws.send_json({"voice": voice.voice_id, "instruct": "自然语气"})
                ready = ws.receive_json()
                assert ready["type"] == "ready"
                ws.send_json({"text": "实时推流合成。"})
                pcm1 = ws.receive_bytes()
                pcm2 = ws.receive_bytes()
                assert len(pcm1) + len(pcm2) == 9600
                seg_done = ws.receive_json()
                assert seg_done["type"] == "segment_done"
                ws.send_json({"type": "end"})
                done = ws.receive_json()
                assert done["type"] == "done"
    finally:
        reset_voice_service_for_tests(None)
        reset_tts_service_for_tests(None)


def test_entrypoint_toggles_tts_subprocess():
    with patch.dict(
        os.environ, {"ENABLE_TTS": "false", "ENABLE_JEV": "false"}, clear=False
    ):
        svcs = launcher.services()
        assert [s.name for s in svcs] == ["r2t2", "api"]
        assert "TTS_URL" not in svcs[1].env

    with patch.dict(
        os.environ, {"ENABLE_TTS": "true", "ENABLE_JEV": "false"}, clear=False
    ):
        svcs = launcher.services()
        assert [s.name for s in svcs] == ["r2t2", "tts", "api"]
        assert svcs[1].url == launcher.TTS_URL_HEALTH
        assert svcs[2].env["TTS_URL"] == "http://127.0.0.1:8003"


def test_tts_non_streaming_uses_engine_stream_false_and_smooth_stitching(tmp_path: Path):
    import asyncio

    sample_wav = _make_wav_file(tmp_path / "ref_clean.wav")
    long_text = "这是一段比较长的测试语音，我们需要检查默认切句上限是否已经收缩到五十五字以内，以及多句拼接是否会自动加上平滑静音停顿和边缘淡入淡出效果。"
    chunks = split_tts_sentences(long_text)
    assert len(chunks) >= 2
    assert all(len(c) <= 55 for c in chunks)

    class _ToneTTSClient:
        is_configured = True

        def __init__(self) -> None:
            self.calls: list[dict] = []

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
        ):
            self.calls.append({"text": text, "stream": stream})
            pcm = (np.ones(2400, dtype="<i2") * 4000).tobytes()

            async def _gen():
                yield pcm

            return 24000, _gen()

    voice_svc = VoiceService(
        db_path=str(tmp_path / "v.db"),
        storage_dir=str(tmp_path / "voices"),
        transcribe_clip_fn=lambda p: "参考",
    )
    voice = asyncio.run(
        voice_svc.register_voice(
            name="清晰度测试", role="officer", source_path=str(sample_wav), prompt_text="测试"
        )
    )
    fake_client = _ToneTTSClient()
    tts_svc = TTSService(client=fake_client)  # type: ignore[arg-type]

    # 1) Non-streaming synthesize_bytes uses stream=False and adds 120ms silence + edge fade
    pcm_bytes, media_type, sr = asyncio.run(
        tts_svc.synthesize_bytes(
            text="这是一句超过三十五个字的完整测试句子用于触发分句拼接效果。这是第二句同样超过三十个字的测试句子确保一定分成两段输出。",
            prompt_wav_path=voice.sample_path,
            prompt_text=voice.prompt_text,
            response_format="pcm",
        )
    )
    assert media_type == "audio/pcm"
    assert sr == 24000
    assert [c["stream"] for c in fake_client.calls] == [False, False]
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    # 2400 (seg1) + 2880 (120ms silence) + 2400 (seg2) = 7680 samples
    assert len(samples) == 7680
    assert samples[0] == 0
    assert samples[-1] == 0
    assert np.all(samples[2400 : 2400 + 2880] == 0)
    assert int(samples[1200]) == 4000

    # 2) Public HTTP API non-streaming vs streaming forwarding
    reset_voice_service_for_tests(voice_svc)
    reset_tts_service_for_tests(tts_svc)
    app = FastAPI()
    app.include_router(tts_router)
    try:
        with TestClient(app) as client:
            fake_client.calls.clear()
            r1 = client.post(
                "/v1/audio/speech",
                json={"input": "单句非流式。", "voice": voice.voice_id, "stream": False},
            )
            assert r1.status_code == 200
            assert fake_client.calls[-1]["stream"] is False

            with open(sample_wav, "rb") as f:
                r2 = client.post(
                    "/v1/tts/clone",
                    data={"text": "单句克隆非流式。", "prompt_text": "测试", "stream": "false"},
                    files={"prompt_audio": ("ref.wav", f, "audio/wav")},
                )
            assert r2.status_code == 200
            assert fake_client.calls[-1]["stream"] is False

            r3 = client.post(
                "/v1/audio/speech",
                json={"input": "单句流式。", "voice": voice.voice_id, "response_format": "pcm", "stream": True},
            )
            assert r3.status_code == 200
            assert fake_client.calls[-1]["stream"] is True
    finally:
        reset_voice_service_for_tests(None)
        reset_tts_service_for_tests(None)
