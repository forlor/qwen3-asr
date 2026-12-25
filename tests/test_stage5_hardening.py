"""Stage 5 hardening tests: P0/P1/P2 fixes for TTS cancellation, single-pass diarization, think filter, and cleanup."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.pipeline import router as pipeline_router
from app.core.config import settings
from app.services.asr.engines import ASRSegmentResult, WordToken
from app.services.jobs import AsyncJobManager, reset_job_manager_for_tests
from app.services.translation import (
    TranslationService,
    reset_translation_service_for_tests,
)
from app.services.translation.openai_provider import _ThinkTagStreamFilter
from app.services.tts import TTSService, reset_tts_service_for_tests, split_tts_sentences
from app.services.tts.server import create_app as create_tts_server_app
from app.services.voices import VoiceService, reset_voice_service_for_tests
from app.utils.audio_splitter import AudioSegment
from app.utils.speaker_diarizer import DiarizationResult, SpeakerSegment


def _make_wav(path: Path, seconds: float = 8.0, sr: int = 16000) -> Path:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    wave_data = (0.25 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) * np.sin(2 * np.pi * 220 * t)).astype(
        np.float32
    )
    sf.write(str(path), wave_data, sr, subtype="PCM_16")
    return path


def test_think_tag_stream_filter_across_chunk_boundaries():
    flt = _ThinkTagStreamFilter()
    chunks = [
        "Hi ",
        "<thi",
        "nk>internal ",
        "reasoning</thi",
        "nk>World",
        " <ok>",
        "<think>hidden</think>!",
    ]
    out = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert out == "Hi World <ok>!"


def test_split_tts_sentences_hard_splits_long_unpunctuated_text():
    zh_long = "今天天气非常不错我们一起去公园散步" * 20
    zh_chunks = split_tts_sentences(zh_long, max_chars=50)
    assert len(zh_chunks) >= 6
    assert all(len(c) <= 50 for c in zh_chunks)
    assert "".join(zh_chunks) == zh_long

    en_long = " ".join(["hello", "world", "testing", "streaming"] * 15)
    en_chunks = split_tts_sentences(en_long, max_chars=40)
    assert len(en_chunks) >= 6
    assert all(len(c) <= 40 for c in en_chunks)
    # Word boundaries should be preserved instead of splitting mid-word.
    assert all(not c.startswith("ello") for c in en_chunks)


def test_tts_server_stream_cancel_does_not_deadlock_lock(tmp_path: Path):
    prompt_wav = _make_wav(tmp_path / "prompt.wav", seconds=1.0, sr=24000)

    class SlowFloodEngine:
        def __init__(self, model_dir: str) -> None:
            self._lock = threading.Lock()
            self.sample_rate = 24000
            self.ready = True
            self.calls = 0

        def load(self) -> None:
            self.ready = True

        def synthesize_pcm_chunks(self, req, cancel_event=None):
            with self._lock:
                self.calls += 1
                limit = 200 if self.calls == 1 else 2
                for _ in range(limit):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    yield b"\x00\x01" * 1024

        def shutdown(self) -> None:
            self.ready = False

    holder: list[SlowFloodEngine] = []

    def _factory(model_dir: str):
        eng = SlowFloodEngine(model_dir)
        holder.append(eng)
        return eng

    app = create_tts_server_app(engine_factory=_factory)
    with TestClient(app) as client:
        # Disconnect after reading just 1 chunk from a 200-chunk stream (exceeds queue maxsize=16).
        with client.stream(
            "POST",
            "/v1/synthesize",
            json={
                "text": "first request that disconnects early",
                "prompt_wav_path": str(prompt_wav),
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            it = resp.iter_bytes()
            first_chunk = next(it)
            assert len(first_chunk) > 0

        # Second request must acquire _lock promptly without deadlock!
        resp2 = client.post(
            "/v1/synthesize",
            json={
                "text": "second request must succeed",
                "prompt_wav_path": str(prompt_wav),
                "stream": True,
            },
        )
        assert resp2.status_code == 200
        assert len(resp2.content) == 4096
        assert holder[0].calls == 2


def test_voice_extraction_runs_nemotron_only_once(tmp_path: Path):
    talk_wav = _make_wav(tmp_path / "talk.wav", seconds=14.0, sr=16000)
    diarize_calls = 0

    def fake_diarize(audio_path: str) -> DiarizationResult:
        nonlocal diarize_calls
        diarize_calls += 1
        probs = np.zeros((1400, 8), dtype=np.float32)
        probs[50:700, 0] = 0.96
        probs[750:1350, 1] = 0.95
        return DiarizationResult(
            segments=[
                SpeakerSegment(0.5, 7.0, "说话人1", 0.96),
                SpeakerSegment(7.5, 13.5, "说话人2", 0.95),
            ],
            probabilities=probs,
            frame_seconds=0.01,
            duration=14.0,
            speaker_ids=("说话人1", "说话人2", None, None, None, None, None, None),
        )

    class FakeEngine:
        aligner = None

        def transcribe_segments(self, segments, **kwargs):
            return [
                ASRSegmentResult(
                    text="你最近改造怎么样？报告警官表现很好。",
                    start_time=segments[0].start_sec,
                    end_time=segments[0].end_sec,
                    word_tokens=[
                        WordToken("你最近改造怎么样？", 0.5, 6.5),
                        WordToken("报告警官表现很好。", 7.5, 13.0),
                    ],
                )
            ]

    class FakeLease:
        async def __aenter__(self):
            return FakeEngine()

        async def __aexit__(self, *args):
            return None

    class FakeRouter:
        async def acquire_engine(self, model_id=None):
            return FakeLease()

    async def fake_llm(**kwargs):
        return {
            "speakers": {
                "说话人1": {"role": "officer", "confidence": 0.95, "reason": "提问"},
                "说话人2": {"role": "inmate", "confidence": 0.95, "reason": "回答"},
            }
        }

    svc = VoiceService(
        db_path=str(tmp_path / "voices.db"),
        storage_dir=str(tmp_path / "voices_store"),
        transcribe_clip_fn=lambda p: "参考片段文本",
        diarize_fn=fake_diarize,
        llm_complete_json_fn=fake_llm,
    )
    try:
        with (
            patch("app.services.voices.service.get_runtime_router", return_value=FakeRouter()),
            patch(
                "app.services.voices.service.AudioSplitter.split_audio_file",
                return_value=[AudioSegment(0, 14000, temp_file=str(talk_wav))],
            ),
        ):
            rec = asyncio.run(
                svc.extract_from_dialogue(
                    uploaded_path=str(talk_wav),
                    auto_register_role="inmate",
                    register_name="单次分离测试",
                )
            )
        assert diarize_calls == 1
        assert rec.status == "completed"
        assert rec.auto_registered_voice_id is not None
    finally:
        svc.close()


def test_queued_pipeline_job_cancel_cleans_prompt_audio(tmp_path: Path):
    main_wav = _make_wav(tmp_path / "main.wav", seconds=1.0, sr=16000)
    prompt_wav = _make_wav(tmp_path / "prompt.wav", seconds=1.0, sr=24000)

    class FakeTTS:
        is_configured = True

    job_mgr = AsyncJobManager(
        db_path=str(tmp_path / "jobs.db"),
        storage_dir=str(tmp_path / "job_files"),
        max_workers=1,
    )
    reset_job_manager_for_tests(job_mgr)
    reset_tts_service_for_tests(TTSService(client=FakeTTS()))  # type: ignore[arg-type]

    app = FastAPI()
    app.include_router(pipeline_router)

    try:
        with TestClient(app) as client:
            with open(main_wav, "rb") as mf, open(prompt_wav, "rb") as pf:
                resp = client.post(
                    "/v1/pipeline/jobs",
                    data={"enable_tts": "true"},
                    files={
                        "file": ("main.wav", mf, "audio/wav"),
                        "tts_prompt_audio": ("prompt.wav", pf, "audio/wav"),
                    },
                )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            rec = job_mgr.get_job(job_id)
            assert rec is not None
            input_path = rec.input_path
            prompt_path = rec.options["pipeline"]["tts_prompt_wav_path"]
            assert input_path and Path(input_path).is_file()
            assert prompt_path and Path(prompt_path).is_file()

            # Cancel while still queued: both staged files must be cleaned immediately.
            del_resp = client.delete(f"/v1/pipeline/jobs/{job_id}")
            assert del_resp.status_code == 200
            assert not Path(input_path).exists()
            assert not Path(prompt_path).exists()
    finally:
        job_mgr.store.close()
        reset_job_manager_for_tests(None)
        reset_tts_service_for_tests(None)


def test_voice_service_uses_independent_voices_db_by_default():
    assert Path(settings.VOICE_DB_PATH).name == "voices.db"
    assert Path(settings.VOICE_DB_PATH) != Path(settings.JOB_DB_PATH)


def test_translation_provider_falls_back_when_chat_template_kwargs_rejected():
    import httpx
    from app.services.translation.base import TranslationRequest
    from app.services.translation.openai_provider import OpenAICompatTranslationProvider

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        payload = _json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "chat_template_kwargs" in payload:
            return httpx.Response(
                400, json={"error": "Extra inputs are not permitted: chat_template_kwargs"}
            )
        return httpx.Response(
            200,
            json={
                "model": "Qwen3.8-Flash",
                "choices": [{"message": {"content": "Hello"}}],
            },
        )

    provider = OpenAICompatTranslationProvider(
        api_base="http://mock-llm:8020/v1",
        api_key="dummy-key",
        model="Qwen3.8-Flash",
        disable_thinking=True,
    )
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(
        provider.translate(
            TranslationRequest(text="你好", source_lang="zh", target_lang="en")
        )
    )
    assert res.translated_text == "Hello"
    assert len(seen_payloads) == 2
    assert "chat_template_kwargs" in seen_payloads[0]
    assert "chat_template_kwargs" not in seen_payloads[1]
    assert provider._chat_template_kwargs_supported is False
    asyncio.run(provider.aclose())


def test_tts_prepare_prompt_wav_resamples_low_sr_to_engine_rate(tmp_path: Path):
    from app.services.tts.server import CosyVoice3Engine

    low_sr_wav = _make_wav(tmp_path / "low_16k.wav", seconds=1.0, sr=16000)
    eng = CosyVoice3Engine(str(tmp_path))
    eng.sample_rate = 24000
    eff, tmp = eng._prepare_prompt_wav(str(low_sr_wav))
    try:
        info = sf.info(eff)
        assert info.samplerate == 24000
        assert info.channels == 1
        assert tmp is not None
    finally:
        if tmp:
            Path(tmp).unlink(missing_ok=True)


def test_find_best_solo_interval_bridges_natural_breath_pauses():
    from app.services.voices.extractor import find_best_solo_interval

    sr = 16000
    duration_sec = 10.0
    frame_sec = 0.01
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    audio = (0.2 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    probs = np.zeros((1000, 8), dtype=np.float32)
    # 3.4s speech + 0.30s breath pause (other speaker silent!) + 3.5s speech => total ~7.2s solo
    probs[100:440, 0] = 0.95
    probs[440:470, 0] = 0.20  # natural 0.30s pause
    probs[470:820, 0] = 0.95

    solo = find_best_solo_interval(
        probabilities=probs,
        frame_seconds=frame_sec,
        speaker_col=0,
        audio=audio,
        sample_rate=sr,
    )
    assert solo is not None
    assert solo.duration_sec >= 6.5
    assert solo.max_other_prob <= 0.10

