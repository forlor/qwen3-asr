"""Stage 6 tests: Safe LLM auto_prosody micro-tag annotation & tag-aware splitting."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.tts import router as tts_router
from app.services.translation import (
    TranslationRequest,
    TranslationResult,
    TranslationService,
    reset_translation_service_for_tests,
)
from app.services.tts import (
    TTSService,
    annotate_inline_prosody,
    balance_strong_tags_across_chunks,
    reset_tts_service_for_tests,
    split_tts_sentences,
)
from app.services.tts.prosody import validate_annotated_text
from app.services.voices import VoiceService, reset_voice_service_for_tests


class _MockTagProvider:
    def __init__(self, output_text: str, *, fail: bool = False) -> None:
        self._output = output_text
        self._fail = fail
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return True

    async def translate(self, req: TranslationRequest) -> TranslationResult:
        raise NotImplementedError

    async def translate_stream(self, req: TranslationRequest) -> AsyncIterator[str]:
        if False:
            yield ""

    async def complete_json(self, **kwargs):
        self.calls += 1
        if self._fail:
            raise RuntimeError("LLM timeout")
        return {"annotated_text": self._output}


def test_validate_annotated_text_preserves_exact_words_and_rejects_edits():
    src = "报告警官，这段时间我确实很愧疚，也认识到了严重错误。"
    valid = "报告警官，[sigh]这段时间我确实很愧疚，[breath]也认识到了<strong>严重错误</strong>。"
    assert validate_annotated_text(src, valid) == valid

    # Reject altered characters (e.g. changing a word or name)
    altered = "报告警官，[sigh]这段时间我真的很愧疚，也认识到了严重错误。"
    assert validate_annotated_text(src, altered) is None

    # Reject unknown tags
    unknown_tag = "报告警官，[happy]这段时间我确实很愧疚，也认识到了严重错误。"
    assert validate_annotated_text(src, unknown_tag) is None

    # Reject unbalanced <strong>
    unbalanced = "报告警官，这段时间我确实很愧疚，也认识到了<strong>严重错误。"
    assert validate_annotated_text(src, unbalanced) is None


def test_annotate_inline_prosody_skips_pretagged_and_falls_back_safely():
    src = "报告警官，这段时间我确实很愧疚。"

    # 1) Valid LLM annotation
    prov_ok = _MockTagProvider("报告警官，[sigh]这段时间我确实<strong>很愧疚</strong>。")
    out = asyncio.run(
        annotate_inline_prosody(src, service=TranslationService(provider=prov_ok))
    )
    assert out == "报告警官，[sigh]这段时间我确实<strong>很愧疚</strong>。"
    assert prov_ok.calls == 1

    # 2) Pre-tagged input skips LLM
    pre = "报告警官，[breath]我明白了。"
    prov_unused = _MockTagProvider("ignored")
    out_pre = asyncio.run(
        annotate_inline_prosody(pre, service=TranslationService(provider=prov_unused))
    )
    assert out_pre == pre
    assert prov_unused.calls == 0

    # 3) LLM error falls back gracefully to original text
    prov_err = _MockTagProvider("", fail=True)
    out_err = asyncio.run(
        annotate_inline_prosody(src, service=TranslationService(provider=prov_err))
    )
    assert out_err == src


def test_sentence_splitter_balances_strong_tags_across_chunks():
    balanced = balance_strong_tags_across_chunks(
        ["第一句<strong>非常重要。", "第二句也</strong>要记住。"]
    )
    assert balanced == [
        "第一句<strong>非常重要。</strong>",
        "<strong>第二句也</strong>要记住。",
    ]
    chunks = split_tts_sentences(
        "第一句很短，<strong>这句话非常重要。第二句也很长所以会被拆开</strong>。",
        max_chars=25,
    )
    for chunk in chunks:
        assert chunk.count("<strong>") == chunk.count("</strong>")


def test_speech_api_auto_prosody_uses_llm_and_keeps_zeroshot_mode(tmp_path: Path):
    ref_wav = tmp_path / "ref.wav"
    t = np.linspace(0, 1.0, 24000, endpoint=False, dtype=np.float32)
    sf.write(str(ref_wav), 0.2 * np.sin(2 * np.pi * 220 * t), 24000, subtype="PCM_16")

    class FakeTTSClient:
        is_configured = True

        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def health(self) -> dict:
            return {"ready": True}

        async def stream_pcm(self, **kwargs):
            self.calls.append(kwargs)
            pcm = (np.zeros(1200, dtype="<i2")).tobytes()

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
            name="测试", role="inmate", source_path=str(ref_wav), prompt_text="测试"
        )
    )
    prov = _MockTagProvider("报告警官，[sigh]这段时间我确实很愧疚。")
    fake_client = FakeTTSClient()

    reset_translation_service_for_tests(TranslationService(provider=prov))
    reset_tts_service_for_tests(TTSService(client=fake_client))  # type: ignore[arg-type]
    reset_voice_service_for_tests(voice_svc)

    app = FastAPI()
    app.include_router(tts_router)
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/audio/speech",
                json={
                    "input": "报告警官，这段时间我确实很愧疚。",
                    "voice": voice.voice_id,
                    "instruct": "",
                    "auto_prosody": True,
                },
            )
            assert resp.status_code == 200
            assert len(fake_client.calls) == 1
            assert fake_client.calls[0]["instruct"] == ""
            assert "[sigh]" in fake_client.calls[0]["text"]
    finally:
        reset_translation_service_for_tests(None)
        reset_tts_service_for_tests(None)
        reset_voice_service_for_tests(None)


def test_cosyvoice3_engine_bypasses_text_frontend_only_when_inline_tags_present(tmp_path: Path):
    from app.services.tts.server import CosyVoice3Engine, SynthesizeRequest

    ref_wav = tmp_path / "ref.wav"
    t = np.linspace(0, 1.0, 24000, endpoint=False, dtype=np.float32)
    sf.write(str(ref_wav), 0.2 * np.sin(2 * np.pi * 220 * t), 24000, subtype="PCM_16")

    class _SpyModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def inference_zero_shot(
            self, text, prompt_text, prompt_wav, *, stream=False, speed=1.0, text_frontend=True
        ):
            self.calls.append({"mode": "zero_shot", "text": text, "text_frontend": text_frontend})
            yield {"tts_speech": np.zeros(1200, dtype=np.float32)}

        def inference_instruct2(
            self, text, instruct, prompt_wav, *, stream=False, speed=1.0, text_frontend=True
        ):
            self.calls.append({"mode": "instruct2", "text": text, "text_frontend": text_frontend})
            yield {"tts_speech": np.zeros(1200, dtype=np.float32)}

    engine = CosyVoice3Engine(str(tmp_path))
    spy = _SpyModel()
    engine._model = spy
    engine.ready = True

    # 1) Plain text keeps text_frontend=True
    list(
        engine.synthesize_pcm_chunks(
            SynthesizeRequest(text="今天天气真不错。", prompt_wav_path=str(ref_wav), prompt_text="你好")
        )
    )
    # 2) Zero-shot with inline tags disables wetext text_frontend
    list(
        engine.synthesize_pcm_chunks(
            SynthesizeRequest(
                text="请大家<strong>认真遵守</strong>规定，[quick_breath]保持秩序。",
                prompt_wav_path=str(ref_wav),
                prompt_text="你好",
            )
        )
    )
    # 3) Instruct2 with inline tags also disables wetext text_frontend
    list(
        engine.synthesize_pcm_chunks(
            SynthesizeRequest(
                text="我知道错了，[sigh]确实非常后悔。",
                prompt_wav_path=str(ref_wav),
                instruct="语气沉重",
            )
        )
    )

    assert [c["text_frontend"] for c in spy.calls] == [True, False, False]


def test_annotate_inline_prosody_caps_excessive_tags():
    # Over-tagged short sentence: [cough] removed, [breath] on short sentence stripped,
    # and excessive sound/strong tags capped cleanly while preserving every character.
    short_src = "今天在监区遵守纪律，积极参加学习活动。"
    noisy_llm = "[cough]今天在[breath]<strong>监区</strong><strong>遵守纪律</strong>，[laughter]积极参加[sigh]<strong>学习活动</strong>。"
    prov = _MockTagProvider(noisy_llm)
    out = asyncio.run(
        annotate_inline_prosody(short_src, service=TranslationService(provider=prov))
    )
    assert "[cough]" not in out
    assert "[breath]" not in out
    assert "[quick_breath]" not in out
    assert out.count("[laughter]") + out.count("[sigh]") <= 1
    assert out.count("<strong>") == 1 and out.count("</strong>") == 1

    # Long sentence downgrades [breath] -> [quick_breath] and keeps density capped
    long_src = "请大家严格遵守监区管理规定，遇到任何家庭困难都要及时向管教民警书面反映情况。"
    long_llm = "请大家严格遵守监区管理规定，[breath]遇到任何<strong>家庭困难</strong>都要[breath]及时向管教民警书面反映情况。"
    out_long = asyncio.run(
        annotate_inline_prosody(
            long_src, service=TranslationService(provider=_MockTagProvider(long_llm))
        )
    )
    assert "[breath]" not in out_long
    assert out_long.count("[quick_breath]") == 1
    assert "<strong>家庭困难</strong>" in out_long
