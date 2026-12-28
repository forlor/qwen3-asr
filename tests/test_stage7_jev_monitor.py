"""Stage 7 tests: Qwen-Audio-3.1-Jev microservice + Intelligent Audio Monitoring & Risk Assessment."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app as main_app
from app.services.asr.engines import ASRFullResult, ASRSegmentResult
from app.services.jev import (
    JevService,
    JevTaskSpec,
    reset_jev_service_for_tests,
)
from app.services.jev.server import _normalize_jev_output, create_app as create_jev_app
from app.services.monitor import (
    AlertWebhookDispatcher,
    KeywordDetector,
    MonitorService,
    SQLiteMonitorStore,
    compute_webhook_signature,
    evaluate_risk,
    extract_acoustic_features,
    reset_monitor_service_for_tests,
)
from app.services.translation import (
    TranslationResult,
    TranslationService,
    reset_translation_service_for_tests,
)


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _make_pcm16_bytes(duration_sec: float = 1.0, freq_hz: float = 440.0, amp: float = 0.25, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wave_f = (np.sin(2.0 * np.pi * freq_hz * t) * amp).astype(np.float32)
    return (wave_f * 32767.0).astype("<i2").tobytes()


class FakeJevEngine:
    def __init__(self, model_dir: str, variant: str = "qwen-audio-3.1-jev-tiny") -> None:
        self.model_dir = model_dir
        self.variant = variant
        self.ready = False
        self.calls: list[tuple[str, list[str]]] = []

    def load(self) -> None:
        self.ready = True

    def decide(self, audio_path: str, tasks: list[JevTaskSpec]) -> dict[str, dict[str, Any]]:
        assert os.path.isfile(audio_path)
        self.calls.append((audio_path, [t.id for t in tasks]))
        out: dict[str, dict[str, Any]] = {}
        for spec in tasks:
            if spec.task == "noul":
                yes_p = 0.91 if spec.id == "conflict_shout" else 0.12
                raw = {"answers": {"q1": {"label": "yes" if yes_p >= 0.5 else "no", "probs": {"yes": yes_p, "no": 1.0 - yes_p}}}}
            elif spec.task == "choice":
                raw = {"answers": {"q1": {"label": "angry", "probs": {"angry": 0.88, "calm": 0.12}}}}
            else:
                score = 4.5 if spec.id == "risk_severity" else 3.8
                raw = {"answers": {"q1": {"score": score, "confidence": 0.9}}}
            out[spec.id] = _normalize_jev_output(spec, raw)
        return out

    def shutdown(self) -> None:
        self.ready = False


class FakeJevClient:
    def __init__(self, *, configured: bool = True, results: dict[str, Any] | None = None) -> None:
        self._configured = configured
        self._results = results or {
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.92, "no_prob": 0.08, "confidence": 0.92},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "angry", "confidence": 0.86, "probabilities": {"angry": 0.86}},
            "risk_severity": {"id": "risk_severity", "task": "score", "score": 4.4, "scale": [1, 5], "confidence": 0.9},
        }
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def health(self) -> dict[str, Any]:
        return {"ready": self._configured, "configured": self._configured, "model": "Qwen-Audio-3.1-Jev-Tiny"}

    async def decide_file(self, *, audio_path: str, tasks=None, presets=None) -> dict[str, Any]:
        self.calls += 1
        return {"model": "qwen-audio-3.1-jev-tiny", "elapsed_ms": 12.5, "results": dict(self._results)}

    async def decide_pcm(self, *, pcm_bytes: bytes, sample_rate: int = 16000, tasks=None, presets=None) -> dict[str, Any]:
        self.calls += 1
        return {"model": "qwen-audio-3.1-jev-tiny", "elapsed_ms": 11.2, "results": dict(self._results)}

    async def decide_windows(self, *, audio_path: str, windows: list[dict[str, Any]], tasks=None, presets=None) -> dict[str, Any]:
        self.calls += 1
        return {
            "model": "qwen-audio-3.1-jev-tiny",
            "elapsed_ms": 15.0,
            "windows": [
                {
                    "start_sec": w["start_sec"],
                    "end_sec": w["end_sec"],
                    "reason": w.get("reason", ""),
                    "results": dict(self._results),
                }
                for w in windows
            ],
        }

    async def aclose(self) -> None:
        return None


class FakeLLMProvider:
    def __init__(self, json_response: dict[str, Any]) -> None:
        self._json_response = json_response

    @property
    def is_configured(self) -> bool:
        return True

    async def translate(self, req) -> TranslationResult:
        return TranslationResult(
            translated_text=f"EN:{req.text}",
            source_lang="zh",
            target_lang="en",
            model="Qwen3.8-Flash",
        )

    async def translate_stream(self, req):
        yield f"EN:{req.text}"

    async def complete_json(self, *, system_prompt: str, user_prompt: str, max_tokens: int = 1024) -> dict[str, Any]:
        return dict(self._json_response)

    async def aclose(self) -> None:
        return None


def test_jev_normalize_and_private_server():
    # Normalize noul, choice, score variants
    noul_spec = JevTaskSpec(id="c1", task="noul", question="shouting?")
    noul_out = _normalize_jev_output(noul_spec, {"answers": {"q1": {"label": "yes", "yes_prob": 0.87}}})
    assert noul_out["label"] == "yes"
    assert noul_out["yes_prob"] == 0.87

    choice_spec = JevTaskSpec(id="e1", task="choice", question="emotion?", choices=["calm", "angry"])
    choice_out = _normalize_jev_output(choice_spec, {"label": "Angry", "probs": {"angry": 0.77, "calm": 0.23}})
    assert choice_out["label"] == "angry"

    score_spec = JevTaskSpec(id="s1", task="score", question="risk?", score_values=[1, 2, 3, 4, 5])
    score_out = _normalize_jev_output(score_spec, {"probabilities": {"4": 0.6, "5": 0.4}})
    assert score_out["score"] == pytest.approx(4.4, abs=0.01)

    with patch.dict(os.environ, {"JEV_INTERNAL_TOKEN": "secret-jev"}):
        jev_app = create_jev_app(engine_factory=FakeJevEngine)
        with TestClient(jev_app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/v1/config").status_code == 401
            cfg = client.get("/v1/config", headers={"Authorization": "Bearer secret-jev"})
            assert cfg.status_code == 200
            assert cfg.json()["ready"] is True

            pcm_b64 = base64.b64encode(_make_pcm16_bytes(0.5)).decode("ascii")
            resp = client.post(
                "/v1/decide",
                headers={"Authorization": "Bearer secret-jev"},
                json={
                    "audio_pcm_base64": pcm_b64,
                    "sample_rate": 16000,
                    "presets": ["conflict_shout", "emotion_state", "risk_severity"],
                    "tasks": [
                        {"id": "custom_alarm", "task": "noul", "question": "Is there an alarm sound?"}
                    ],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["results"]["conflict_shout"]["label"] == "yes"
            assert data["results"]["emotion_state"]["label"] == "angry"
            assert data["results"]["risk_severity"]["score"] == 4.5
            assert "custom_alarm" in data["results"]

            bad = client.post(
                "/v1/decide",
                headers={"Authorization": "Bearer secret-jev"},
                json={"audio_pcm_base64": pcm_b64, "presets": ["nonexistent_preset"]},
            )
            assert bad.status_code == 400


def test_keyword_detector_exact_pinyin_and_hot_reload(tmp_path: Path):
    store = SQLiteMonitorStore(str(tmp_path / "monitor.db"))
    try:
        detector = KeywordDetector(store, seed_defaults=True)
        assert detector.keyword_count >= 40

        # Exact match
        exact_hits = detector.scan("他情绪崩溃喊着要自杀和越狱")
        exact_words = {h["word"] for h in exact_hits}
        assert "自杀" in exact_words
        assert "越狱" in exact_words
        assert all(h["match_type"] == "exact" for h in exact_hits if h["word"] in {"自杀", "越狱"})

        # Homophone Pinyin match (no duplicate exact hit)
        homophone_hits = detector.scan("晚上准备紫纱或者月玉，明天川公")
        homophone_map = {h["word"]: h for h in homophone_hits}
        assert "自杀" in homophone_map and homophone_map["自杀"]["match_type"] == "pinyin"
        assert "越狱" in homophone_map and homophone_map["越狱"]["match_type"] == "pinyin"
        assert "串供" in homophone_map and homophone_map["串供"]["match_type"] == "pinyin"

        # Hot add & delete
        added = store.upsert_keyword(word="暗号老地方", category="collusion", severity="high", match_mode="exact")
        detector.reload()
        assert any(h["word"] == "暗号老地方" for h in detector.scan("明天暗号老地方见"))
        store.delete_keyword(added.keyword_id)
        detector.reload()
        assert not any(h["word"] == "暗号老地方" for h in detector.scan("明天暗号老地方见"))
    finally:
        store.close()


def test_objective_acoustic_features():
    sr = 16000
    # 1) Silent / dead mic
    silent = np.zeros(sr * 2, dtype=np.float32)
    feat_silent = extract_acoustic_features(silent, sr)
    assert "mic_muted_or_dead" in feat_silent["anomalies"]
    assert feat_silent["silence_ratio"] == 1.0

    # 2) Quiet speech followed by sudden loud clipped shout
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    quiet = np.sin(2 * np.pi * 300 * t[: int(sr * 1.7)]) * 0.04
    loud = np.clip(np.sin(2 * np.pi * 300 * t[int(sr * 1.7) :]) * 2.5, -1.0, 1.0)
    burst = np.concatenate([quiet, loud]).astype(np.float32)
    segments = [
        {"start": 0.0, "end": 1.2, "speaker": "说话人1", "text": "你冷静点"},
        {"start": 0.6, "end": 1.8, "speaker": "说话人2", "text": "我不听你胡说"},
    ]
    feat_burst = extract_acoustic_features(burst, sr, text="你冷静点我不听你胡说", segments=segments)
    assert "sudden_loud_spike" in feat_burst["anomalies"]
    assert "audio_clipping" in feat_burst["anomalies"]
    assert "heavy_speaker_overlap" in feat_burst["anomalies"]
    assert feat_burst["speaker_overlap_ratio"] >= 0.25


def test_monitor_analyze_webhook_evidence_ack_and_llm_false_positive(tmp_path: Path):
    received_webhooks: list[tuple[dict[str, str], bytes]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        received_webhooks.append((dict(request.headers), request.content))
        return httpx.Response(200, json={"ok": True})

    mon = MonitorService(
        db_path=str(tmp_path / "mon.db"),
        storage_dir=str(tmp_path / "alerts"),
        seed_defaults=True,
    )
    mon.dispatcher = AlertWebhookDispatcher(
        mon.store,
        worker_count=1,
        retry_base_delay=0.01,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport)),
    )

    wav_path = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    samples = (np.sin(2 * np.pi * 440 * t) * 0.2).astype(np.float32)
    wav_path.write_bytes(_make_wav_bytes(samples, sr))

    fake_jev = FakeJevClient(configured=True)
    reset_jev_service_for_tests(JevService(client=fake_jev))
    reset_monitor_service_for_tests(mon)

    async def _run():
        await mon.start()
        try:
            with patch.object(settings, "MONITOR_WEBHOOK_SECRET", "wh-secret-123"):
                res = await mon.analyze_audio(
                    str(wav_path),
                    asr_payload={
                        "text": "我不想活了我要自杀",
                        "segments": [{"start": 0.2, "end": 1.8, "speaker": "说话人1", "text": "我不想活了我要自杀"}],
                    },
                    enable_jev=True,
                    enable_llm_review=False,
                    alert_threshold="medium",
                    webhook_url="http://biz.local/hook",
                )
                await mon.dispatcher.flush(timeout=3.0)
        finally:
            await mon.stop()
        return res

    try:
        res = asyncio.run(_run())
        assert res["risk_level"] == "critical"
        assert res["risk_score"] >= 80.0
        assert res["alert"] is not None
        alert_id = res["alert"]["alert_id"]
        assert res["alert"]["evidence_url"] == f"/v1/monitor/alerts/{alert_id}/evidence"

        # Verify HMAC-signed webhook delivered & SQLite updated
        assert len(received_webhooks) == 1
        wh_headers, wh_body = received_webhooks[0]
        expected_sig = compute_webhook_signature(wh_body, "wh-secret-123")
        assert wh_headers.get("x-asrserve-signature") == expected_sig
        assert json.loads(wh_body)["event"] == "monitor.alert.triggered"
        persisted = mon.get_alert(alert_id)
        assert persisted is not None
        assert persisted.webhook_status == "delivered"
        assert persisted.evidence_path and Path(persisted.evidence_path).is_file()

        # Verify REST alert detail, evidence download, and ack disposition
        with patch.object(settings, "API_KEY", None), patch.object(settings, "API_KEYS", {}):
            client = TestClient(main_app)
            r_detail = client.get(f"/v1/monitor/alerts/{alert_id}")
            assert r_detail.status_code == 200
            r_ev = client.get(f"/v1/monitor/alerts/{alert_id}/evidence")
            assert r_ev.status_code == 200
            assert r_ev.content[:4] == b"RIFF"

            r_ack = client.post(
                f"/v1/monitor/alerts/{alert_id}/ack",
                json={"status": "resolved", "operator": "王警官", "note": "已现场核查处置"},
            )
            assert r_ack.status_code == 200
            assert r_ack.json()["status"] == "resolved"
            assert r_ack.json()["operator"] == "王警官"

        # Verify LLM false-positive suppression downgrades policy-quoting hit
        reset_translation_service_for_tests(
            TranslationService(
                provider=FakeLLMProvider(
                    {
                        "confirmed": False,
                        "is_false_positive": True,
                        "adjusted_risk_level": "none",
                        "adjusted_risk_score": 5,
                        "implicit_categories": [],
                        "rationale": "民警正在宣读监规中关于禁止自杀的条款，非真实自伤风险",
                        "recommended_action": "正常记录，无需干预",
                    }
                )
            )
        )
        res_fp = asyncio.run(
            mon.analyze_audio(
                str(wav_path),
                asr_payload={"text": "监规明确要求禁止一切自杀自残行为", "segments": []},
                enable_jev=False,
                enable_llm_review=True,
                alert_threshold="medium",
                save_alert=True,
            )
        )
        assert res_fp["risk_level"] == "none"
        assert res_fp["llm_review"]["is_false_positive"] is True
        assert res_fp["alert"] is None
    finally:
        reset_translation_service_for_tests(None)
        reset_jev_service_for_tests(None)
        reset_monitor_service_for_tests(None)


def test_rest_jev_keywords_status_metrics_and_pipeline_offline_monitor(tmp_path: Path):
    mon = MonitorService(
        db_path=str(tmp_path / "mon_api.db"),
        storage_dir=str(tmp_path / "alerts_api"),
        seed_defaults=True,
    )
    fake_jev = FakeJevClient(configured=True)
    reset_jev_service_for_tests(JevService(client=fake_jev))
    reset_monitor_service_for_tests(mon)

    wav_bytes = _make_wav_bytes(
        (np.sin(2 * np.pi * 440 * np.linspace(0, 1.5, 24000, endpoint=False)) * 0.25).astype(np.float32),
        16000,
    )

    class _FakeOfflineSvc:
        async def start_transcription(self, **kwargs):
            opts = kwargs.get("options")
            if opts and opts.retain_normalized_path:
                Path(opts.retain_normalized_path).parent.mkdir(parents=True, exist_ok=True)
                Path(opts.retain_normalized_path).write_bytes(wav_bytes)

            async def _done():
                return ASRFullResult(
                    text="别承认，我们明天统一口径串供",
                    segments=[
                        ASRSegmentResult(
                            text="别承认，我们明天统一口径串供",
                            start_time=0.0,
                            end_time=1.5,
                            speaker_id="说话人1",
                        )
                    ],
                    duration=1.5,
                )

            return asyncio.create_task(_done())

    try:
        with (
            patch.object(settings, "API_KEY", None),
            patch.object(settings, "API_KEYS", {}),
            patch("app.api.v1.pipeline.get_offline_transcription_service", return_value=_FakeOfflineSvc()),
        ):
            client = TestClient(main_app)

            # 1) Jev presets & standalone decide
            r_presets = client.get("/v1/audio/jev/presets")
            assert r_presets.status_code == 200
            assert len(r_presets.json()["presets"]) == 10

            r_jev = client.post(
                "/v1/audio/jev",
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
                data={"presets": "conflict_shout,emotion_state"},
            )
            assert r_jev.status_code == 200
            assert r_jev.json()["results"]["conflict_shout"]["label"] == "yes"

            # 2) Keyword CRUD & scan
            r_add = client.post(
                "/v1/monitor/keywords",
                json={"word": "特殊测试词", "category": "custom", "severity": "high", "match_mode": "exact"},
            )
            assert r_add.status_code == 200
            kw_id = r_add.json()["items"][0]["keyword_id"]

            r_scan = client.post(
                "/v1/monitor/keywords/scan",
                json={"text": "这里包含特殊测试词和紫纱", "enable_pinyin": True},
            )
            assert r_scan.status_code == 200
            found_words = {h["word"] for h in r_scan.json()["hits"]}
            assert {"特殊测试词", "自杀"}.issubset(found_words)

            assert client.delete(f"/v1/monitor/keywords/{kw_id}").status_code == 200

            # 3) Composable /v1/pipeline/offline with enable_monitor=true
            r_pipe = client.post(
                "/v1/pipeline/offline",
                files={"file": ("talk.wav", wav_bytes, "audio/wav")},
                data={
                    "enable_monitor": "true",
                    "monitor_enable_jev": "true",
                    "monitor_alert_threshold": "medium",
                },
            )
            assert r_pipe.status_code == 200
            body = r_pipe.json()
            assert body["monitor"]["enabled"] is True
            assert body["monitor"]["risk_level"] in {"high", "critical"}
            assert any(h["word"] == "串供" for h in body["monitor"]["keyword_hits"])
            assert body["monitor"]["alert"] is not None
            assert "monitor" in body["timings_ms"]

            # 4) /v1/status & /metrics
            r_status = client.get("/v1/status")
            assert r_status.status_code == 200
            st = r_status.json()
            assert st["jev_ready"] is True
            assert st["monitor_keywords_count"] >= 40
            assert st["monitor_pending_alerts"] >= 1

            r_metrics = client.get("/metrics")
            assert r_metrics.status_code == 200
            assert "asr_jev_requests_total" in r_metrics.text
            assert "asr_monitor_alerts_total" in r_metrics.text
            assert "asr_monitor_keyword_hits_total" in r_metrics.text
    finally:
        reset_jev_service_for_tests(None)
        reset_monitor_service_for_tests(None)


def test_realtime_websocket_pipeline_with_monitor_and_graceful_jev_degradation(tmp_path: Path):
    mon = MonitorService(
        db_path=str(tmp_path / "mon_ws.db"),
        storage_dir=str(tmp_path / "alerts_ws"),
        seed_defaults=True,
    )
    fake_jev = FakeJevClient(configured=True)
    reset_jev_service_for_tests(JevService(client=fake_jev))
    reset_monitor_service_for_tests(mon)

    class _FakeUpstream:
        def __init__(self) -> None:
            self._events = [
                {"delta": "我现在", "utterance": 0, "audio_ms": 640, "utterance_end": False, "done": False},
                {"delta": "想自杀", "utterance": 0, "audio_ms": 1280, "utterance_end": True, "done": False},
                {"delta": "", "utterance": 0, "audio_ms": 1280, "utterance_end": False, "done": True},
            ]
            self._ended = asyncio.Event()

        async def send(self, payload) -> None:
            if payload == "end":
                self._ended.set()

        async def next_event(self) -> dict[str, Any]:
            if len(self._events) == 1:
                await self._ended.wait()
            return self._events.pop(0)

    @asynccontextmanager
    async def _fake_open_stream(config):
        up = _FakeUpstream()
        yield up, {"ready": True, "protocol_version": 1, "max_session_seconds": 3600}

    async def _fake_receive_event(upstream):
        return await upstream.next_event()

    class _NoOpSpeakers:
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

    pcm_chunk = _make_pcm16_bytes(0.8, amp=0.25)

    try:
        with (
            patch.object(settings, "API_KEY", None),
            patch.object(settings, "API_KEYS", {}),
            patch("app.services.realtime.gateway.open_stream", _fake_open_stream),
            patch("app.services.realtime.gateway.receive_event", _fake_receive_event),
            patch("app.services.realtime.gateway.SpeakerStream", _NoOpSpeakers),
        ):
            client = TestClient(main_app)
            with client.websocket_connect("/v1/pipeline/stream") as ws:
                ws.send_json(
                    {
                        "context": "谈话监听测试",
                        "monitor": {
                            "enabled": True,
                            "enable_keywords": True,
                            "enable_jev": True,
                            "jev_interval_sec": 2.0,
                            "alert_threshold": "medium",
                            "session_id": "sess-test-01",
                        },
                    }
                )
                ready = ws.receive_json()
                assert ready["ready"] is True
                assert ready["monitor"] is True
                assert ready["monitor_session_id"] == "sess-test-01"

                ws.send_bytes(pcm_chunk)
                ws.send_text("end")

                events: list[dict[str, Any]] = []
                while True:
                    ev = ws.receive_json()
                    events.append(ev)
                    if ev.get("done") is True:
                        break

            event_types = [e.get("type") for e in events if e.get("type")]
            assert "sensitive_hit" in event_types
            assert "jev_decision" in event_types
            assert "risk_alert" in event_types
            # Verify alert persisted in SQLite
            alerts = mon.list_alerts(session_id="sess-test-01")
            assert len(alerts) >= 1
            assert alerts[0]["source"] == "realtime"

            # Graceful degradation when Jev is unconfigured (strict_jev=False)
            reset_jev_service_for_tests(JevService(client=FakeJevClient(configured=False)))
            with client.websocket_connect("/v1/pipeline/stream") as ws:
                ws.send_json(
                    {
                        "context": "",
                        "monitor": {
                            "enabled": True,
                            "enable_keywords": True,
                            "enable_jev": True,
                            "strict_jev": False,
                            "alert_threshold": "medium",
                            "session_id": "sess-degraded-02",
                        },
                    }
                )
                assert ws.receive_json()["monitor"] is True
                ws.send_bytes(pcm_chunk)
                ws.send_text("end")
                ev2 = []
                while True:
                    ev = ws.receive_json()
                    ev2.append(ev)
                    if ev.get("done") is True:
                        break
            assert any(e.get("type") == "sensitive_hit" for e in ev2)
            assert any(e.get("type") == "risk_alert" for e in ev2)
    finally:
        reset_jev_service_for_tests(None)
        reset_monitor_service_for_tests(None)
