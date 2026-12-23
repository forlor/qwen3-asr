"""Stage 1 tests: Translation module (zh <-> en, glossary, batch, SSE stream, realtime bridge)."""

from __future__ import annotations

import json
import unittest
from collections.abc import AsyncIterator
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.translate import router as translate_router
from app.core.config import settings
from app.services.translation import (
    OpenAICompatTranslationProvider,
    RealtimeTranslationBridge,
    TranslationProvider,
    TranslationRequest,
    TranslationResult,
    TranslationService,
    detect_zh_en,
    reset_translation_service_for_tests,
    resolve_language_pair,
)
from app.services.translation.openai_provider import build_translation_messages


class _FakeProvider(TranslationProvider):
    def __init__(self, configured: bool = True) -> None:
        self._configured = configured
        self.calls: list[TranslationRequest] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def translate(self, request: TranslationRequest) -> TranslationResult:
        self.calls.append(request)
        src, tgt = resolve_language_pair(
            request.text, request.source_lang, request.target_lang
        )
        translated = (
            f"[EN] {request.text}" if tgt == "en" else f"[ZH] {request.text}"
        )
        return TranslationResult(
            source_text=request.text,
            translated_text=translated,
            source_lang=src,
            target_lang=tgt,
            model="qwen4-25b-a3b",
            latency_ms=12.5,
        )

    async def translate_stream(
        self, request: TranslationRequest
    ) -> AsyncIterator[str]:
        self.calls.append(request)
        yield "Hello "
        yield "world."

    async def complete_json(
        self, *, system_prompt: str, user_prompt: str, max_tokens: int = 1024
    ) -> dict[str, object]:
        return {"ok": True}


class Stage1TranslationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.provider = _FakeProvider()
        self.service = TranslationService(provider=self.provider)
        reset_translation_service_for_tests(self.service)

    def tearDown(self) -> None:
        reset_translation_service_for_tests(None)

    def test_language_detection_and_prompt_builder(self) -> None:
        self.assertEqual(detect_zh_en("你好世界，今天开会"), "zh")
        self.assertEqual(detect_zh_en("Hello world, let's review the ASR base."), "en")
        self.assertEqual(resolve_language_pair("你好", "auto", "auto"), ("zh", "en"))
        self.assertEqual(resolve_language_pair("Hello", "auto", "auto"), ("en", "zh"))

        msgs = build_translation_messages(
            TranslationRequest(
                text="光谷水投项目启动",
                glossary={"光谷水投": "Optics Valley Water"},
                context="水务评审会",
                history=(("大家好", "Hello everyone"),),
            ),
            source_lang="zh",
            target_lang="en",
        )
        self.assertIn("Optics Valley Water", msgs[0]["content"])
        self.assertIn("水务评审会", msgs[0]["content"])
        self.assertEqual(msgs[1]["content"], "大家好")
        self.assertEqual(msgs[2]["content"], "Hello everyone")
        self.assertEqual(msgs[-1]["content"], "光谷水投项目启动")

    def test_openai_provider_disables_thinking_in_payload(self) -> None:
        provider = OpenAICompatTranslationProvider(
            api_base="http://192.168.2.240:8000/v1",
            model="qwen4-25b-a3b",
            disable_thinking=True,
        )
        payload = provider._build_payload([{"role": "user", "content": "hi"}])
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(
            provider._endpoint(), "http://192.168.2.240:8000/v1/chat/completions"
        )

    def test_translate_http_endpoints_single_batch_and_sse(self) -> None:
        app = FastAPI()
        app.include_router(translate_router)
        client = TestClient(app)

        with patch.object(settings, "API_KEY", None), patch.object(
            settings, "API_KEYS", {}
        ):
            r = client.post(
                "/v1/translate",
                json={
                    "text": "大家好，欢迎来到评审会。",
                    "source_lang": "auto",
                    "target_lang": "auto",
                    "glossary": {"评审会": "review meeting"},
                },
            )
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual(body["source_lang"], "zh")
            self.assertEqual(body["target_lang"], "en")
            self.assertEqual(body["translated_text"], "[EN] 大家好，欢迎来到评审会。")

            rb = client.post(
                "/v1/translate/batch",
                json={"texts": ["你好", "Good morning"]},
            )
            self.assertEqual(rb.status_code, 200, rb.text)
            items = rb.json()["items"]
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["target_lang"], "en")
            self.assertEqual(items[1]["target_lang"], "zh")

            rs = client.post(
                "/v1/translate",
                json={"text": "你好世界", "stream": True},
            )
            self.assertEqual(rs.status_code, 200)
            self.assertIn("Hello ", rs.text)
            self.assertIn("[DONE]", rs.text)

    async def test_realtime_translation_bridge_debounces_and_finalizes(self) -> None:
        bridge = RealtimeTranslationBridge(
            direction="zh2en",
            min_delta_chars=4,
            min_interval_sec=0.0,
            service=self.service,
        )
        # Too short -> debounced
        ev1 = await bridge.on_asr_event(
            {"delta": "你好", "utterance": 0, "utterance_end": False, "done": False}
        )
        self.assertEqual(ev1, [])

        # Reaches min_delta_chars -> emits partial delta translation
        ev2 = await bridge.on_asr_event(
            {"delta": "，各位领导", "utterance": 0, "utterance_end": False, "done": False}
        )
        self.assertEqual(len(ev2), 1)
        self.assertEqual(ev2[0]["type"], "translation_delta")
        self.assertEqual(ev2[0]["translated_text"], "[EN] 你好，各位领导")

        # Utterance ends -> emits final translation and appends to history
        ev3 = await bridge.on_asr_event(
            {"delta": "。", "utterance": 0, "utterance_end": True, "done": False}
        )
        self.assertEqual(len(ev3), 1)
        self.assertEqual(ev3[0]["type"], "translation_final")
        self.assertTrue(ev3[0]["final"])
        self.assertEqual(ev3[0]["translated_text"], "[EN] 你好，各位领导。")


if __name__ == "__main__":
    unittest.main()
