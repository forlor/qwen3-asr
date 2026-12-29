"""Permanent engineering quality gates: AST size limits, upstream Jev v0.6.4 contract,
real OfflineTranscriptionService audio retention, and O(1) realtime monitor guarantees.
"""

from __future__ import annotations

import ast
import asyncio
import io
import os
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.services.asr.engines import ASRFullResult, ASRSegmentResult
from app.services.asr.offline_transcription_service import OfflineTranscriptionService
from app.services.asr.runtime.router import RuntimeRouter
from app.services.jev import JEV_PRESETS, JevService, JevTaskSpec, reset_jev_service_for_tests
from app.services.jev.engine import _build_official_request, _normalize_jev_output
from app.services.jev.server import create_app as create_jev_app
from app.services.monitor import MonitorService, reset_monitor_service_for_tests
from app.utils.audio import NormalizedAudio


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (np.sin(2.0 * np.pi * 440.0 * t) * 0.25).astype(np.float32)
    pcm = (samples * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_ast_no_god_classes_or_god_functions():
    """Enforce modular file, class, and function size limits across Jev, Monitor, and Gateway."""
    target_files = [
        *sorted(Path("app/services/jev").glob("*.py")),
        *sorted(Path("app/services/monitor").glob("*.py")),
        Path("app/services/realtime/gateway.py"),
        Path("app/services/realtime/sidecars.py"),
        Path("app/services/realtime/speakers.py"),
        Path("app/services/asr/text_corrector.py"),
        Path("app/utils/diarization_audio.py"),
        Path("app/api/v1/demo.py"),
    ]
    max_file_lines = 450
    max_class_lines = 300
    max_func_lines = 135

    violations: list[str] = []
    for path in target_files:
        source = path.read_text(encoding="utf-8")
        lines = len(source.splitlines())
        if lines > max_file_lines:
            violations.append(f"{path}: {lines} lines > {max_file_lines}")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                clen = (node.end_lineno or node.lineno) - node.lineno + 1
                if clen > max_class_lines:
                    violations.append(f"{path}::{node.name}: {clen} lines > {max_class_lines}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                flen = (node.end_lineno or node.lineno) - node.lineno + 1
                if flen > max_func_lines:
                    violations.append(f"{path}::{node.name}: {flen} lines > {max_func_lines}")

    assert not violations, "Architecture size gate failed:\n" + "\n".join(violations)


def test_monitor_async_functions_do_not_call_sync_disk_or_sqlite_writes():
    """Prevent accidental event-loop blocking in app/services/monitor async coroutines."""
    forbidden_calls = {"_write_pcm16_wav", "create_alert", "_persist_sync", "extract_acoustic_features"}
    violations: list[str] = []
    for path in sorted(Path("app/services/monitor").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    func = inner.func
                    name = (
                        func.attr
                        if isinstance(func, ast.Attribute)
                        else (func.id if isinstance(func, ast.Name) else "")
                    )
                    if name in forbidden_calls:
                        violations.append(f"{path}::{node.name} calls sync {name}() directly")
    assert not violations, "Event-loop blocking violation:\n" + "\n".join(violations)


def test_official_qwen_audio_jev_v064_protocol_contract():
    """Verify every built-in preset and output parser strictly conforms to Qwen-Audio-Jev v0.6.4."""
    for name, spec in JEV_PRESETS.items():
        req = _build_official_request(spec, audio_path="/tmp/fake.wav")
        assert "choices" not in req, f"Preset {name} must use 'criteria', not unknown 'choices'"
        assert req["task"] in {"noul", "choice", "score"}
        if req["task"] == "noul":
            assert req["criteria"] == [0, 1]
        elif req["task"] == "choice":
            assert isinstance(req["criteria"], dict) and 2 <= len(req["criteria"]) <= 64
        elif req["task"] == "score":
            assert isinstance(req["criteria"], list) and 2 <= len(req["criteria"]) <= 10
            assert all(isinstance(x, str) and x.strip() for x in req["criteria"])
            assert len(set(req["criteria"])) == len(req["criteria"])
            assert len(req["score_values"]) == len(req["criteria"])
            assert req["score_values"] == sorted(set(req["score_values"]))

    # Official v0.6.4 noul answer_for output: {"type": "noul", "noul": 0.93}
    noul_out = _normalize_jev_output(
        JEV_PRESETS["conflict_shout"],
        {"model": "qwen-audio-3.1-jev-tiny", "answers": {"q1": {"type": "noul", "noul": 0.93}}},
    )
    assert noul_out["label"] == "yes"
    assert noul_out["yes_prob"] == pytest.approx(0.93, abs=1e-4)
    assert noul_out["no_prob"] == pytest.approx(0.07, abs=1e-4)

    # Official v0.6.4 choice answer_for output: {"type": "choice", "choice": "angry", "probabilities": ...}
    choice_out = _normalize_jev_output(
        JEV_PRESETS["emotion_state"],
        {
            "model": "qwen-audio-3.1-jev-tiny",
            "answers": {
                "q1": {
                    "type": "choice",
                    "choice": "angry",
                    "probabilities": {"calm": 0.05, "anxious": 0.05, "sad": 0.03, "angry": 0.85, "fearful": 0.02},
                }
            },
        },
    )
    assert choice_out["label"] == "angry"
    assert choice_out["confidence"] == pytest.approx(0.85, abs=1e-4)

    # Official v0.6.4 score answer_for output: mapped_score is 1..5, score is 0..4 index!
    score_out = _normalize_jev_output(
        JEV_PRESETS["risk_severity"],
        {
            "model": "qwen-audio-3.1-jev-tiny",
            "answers": {
                "q1": {
                    "type": "score",
                    "score": 3.4,
                    "mapped_score": 4.4,
                    "probabilities": {"3": 0.6, "4": 0.4},
                }
            },
        },
    )
    assert score_out["score"] == pytest.approx(4.4, abs=1e-3)


def test_jev_server_batched_windows_single_http_call(tmp_path: Path):
    """Verify /v1/decide windows=[...] slices audio_path directly in 1 HTTP call."""
    wav_path = tmp_path / "long.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_sec=3.0, sr=16000))

    class _WindowAwareFakeEngine:
        def __init__(self, model_dir: str, variant: str = "qwen-audio-3.1-jev-tiny") -> None:
            self.ready = False
            self.window_batches = 0

        def load(self) -> None:
            self.ready = True

        def decide_windows(self, audio_path: str, windows: list[dict], tasks: list[JevTaskSpec]) -> list[dict]:
            assert os.path.isfile(audio_path)
            self.window_batches += 1
            return [
                {
                    "start_sec": w["start_sec"],
                    "end_sec": w["end_sec"],
                    "reason": w.get("reason", ""),
                    "results": {
                        t.id: _normalize_jev_output(t, {"type": "noul", "noul": 0.88})
                        for t in tasks
                    },
                }
                for w in windows
            ]

        def shutdown(self) -> None:
            self.ready = False

    jev_app = create_jev_app(engine_factory=_WindowAwareFakeEngine)
    with TestClient(jev_app) as client:
        resp = client.post(
            "/v1/decide",
            json={
                "audio_path": str(wav_path),
                "presets": ["conflict_shout", "distress_cry"],
                "windows": [
                    {"start_sec": 0.0, "end_sec": 1.5, "reason": "keyword_hit"},
                    {"start_sec": 1.5, "end_sec": 3.0, "reason": "coverage"},
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["windows"]) == 2
        assert body["windows"][0]["results"]["conflict_shout"]["yes_prob"] == pytest.approx(0.88)
        assert jev_app.state.engine.window_batches == 1


def test_real_offline_transcription_retains_normalized_wav_for_monitor_and_cleans_up(tmp_path: Path):
    """End-to-end ownership test using REAL OfflineTranscriptionService + AudioProcessingService.prepare()."""
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    src_wav = tmp_path / "uploaded.wav"
    src_wav.write_bytes(_make_wav_bytes(duration_sec=2.0, sr=16000))

    mon = MonitorService(
        db_path=str(tmp_path / "mon_real.db"),
        storage_dir=str(tmp_path / "alerts_real"),
        seed_defaults=True,
    )
    reset_monitor_service_for_tests(mon)

    class _FakeJevWindowClient:
        is_configured = True

        async def health(self):
            return {"ready": True, "configured": True}

        async def decide_windows(self, *, audio_path: str, windows: list[dict], tasks=None, presets=None):
            # Must receive a real existing 16kHz WAV even AFTER AudioProcessingService deleted uploaded_path!
            assert os.path.isfile(audio_path)
            return {
                "model": "qwen-audio-3.1-jev-tiny",
                "elapsed_ms": 10.0,
                "windows": [
                    {
                        "start_sec": w["start_sec"],
                        "end_sec": w["end_sec"],
                        "reason": w.get("reason", ""),
                        "results": {
                            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.9, "no_prob": 0.1, "confidence": 0.9}
                        },
                    }
                    for w in windows
                ],
            }

        async def aclose(self):
            return None

    reset_jev_service_for_tests(JevService(client=_FakeJevWindowClient()))

    router = RuntimeRouter(max_concurrent=1)

    def _infer(*, audio_path: str, **kwargs):
        assert os.path.isfile(audio_path)
        return ASRFullResult(
            text="我要越狱逃跑",
            segments=[ASRSegmentResult("我要越狱逃跑", 0.1, 1.9, speaker_id="说话人1")],
            duration=2.0,
        )

    try:
        with (
            patch.object(settings, "TEMP_DIR", str(temp_dir)),
            patch("app.services.audio.audio_service.normalize_audio_for_asr", side_effect=lambda p, sr=16000: NormalizedAudio(p)),
            patch("app.services.asr.runtime.router.get_model_manager", return_value=SimpleNamespace()),
            patch("app.services.asr.offline_transcription_service.get_default_offline_model_id", return_value="confucius4-r2t2"),
            patch.object(router, "resolve_model_id", return_value="confucius4-r2t2"),
            patch.object(router, "_get_engine", return_value=SimpleNamespace(transcribe_long_audio=_infer)),
            patch("app.services.asr.offline_transcription_service.get_runtime_router", return_value=router),
            patch("app.services.asr.offline_transcription_service.get_offline_transcription_service", return_value=OfflineTranscriptionService()),
        ):
            res = asyncio.run(
                mon.analyze_audio(
                    str(src_wav),
                    asr_payload=None,
                    enable_jev=True,
                    enable_llm_review=False,
                    alert_threshold="medium",
                )
            )
            assert res["duration_sec"] == pytest.approx(2.0, abs=0.05)
            assert res["acoustic_features"]["rms_db"] > -40.0
            assert res["jev_results"]["conflict_shout"]["label"] == "yes"
            assert res["alert"] is not None
            persisted = mon.get_alert(res["alert"]["alert_id"])
            assert persisted is not None and persisted.evidence_path and Path(persisted.evidence_path).is_file()
            # Both uploaded.wav (owned by AudioProcessingService) and retained temp WAV must be cleaned!
            assert not src_wav.exists()
            assert list(temp_dir.iterdir()) == []
    finally:
        reset_jev_service_for_tests(None)
        reset_monitor_service_for_tests(None)


def test_realtime_monitor_o1_tail_scan_hit_preservation_and_no_duplicate_session_end(tmp_path: Path):
    """Verify O(1) cross-chunk boundary scanning, periodic hit preservation, and non-duplicate session_end."""
    mon = MonitorService(
        db_path=str(tmp_path / "mon_rt.db"),
        storage_dir=str(tmp_path / "alerts_rt"),
        seed_defaults=True,
    )
    try:
        bridge = mon.create_realtime_bridge(
            session_id="sess-o1",
            enable_keywords=True,
            enable_pinyin=True,
            enable_jev=False,
            alert_threshold="medium",
        )
        # 1) Feed a 500-char benign monologue, then split a sensitive word across two tiny deltas
        assert bridge.scan_delta("正常谈话内容。" * 72) == []  # 504 chars
        assert bridge.scan_delta("他打算晚上准备越") == []
        hits = bridge.scan_delta("狱，并且明天紫纱")
        words = {h["word"] for h in hits}
        assert {"越狱", "自杀"}.issubset(words)
        yueyu_hit = next(h for h in hits if h["word"] == "越狱")
        assert yueyu_hit["start_pos"] == 504 + 7
        assert "准备越狱" in yueyu_hit["excerpt"]

        # 2) Periodic window fires mid-sentence: must NOT erase utterance hits for utterance_end
        pcm = (np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, 16000, endpoint=False)) * 0.2 * 32767).astype("<i2").tobytes()
        bridge.feed_audio(pcm)
        asyncio.run(bridge.evaluate_window(pcm_bytes=pcm, trigger="periodic"))
        _, excerpt, all_hits = bridge.finalize_utterance()
        assert len(all_hits) >= 2
        assert "越狱" in excerpt

        # 3) After snapshot_audio_window(mark_evaluated=True) with empty utterance, has_unevaluated_tail() is False
        bridge.snapshot_audio_window(mark_evaluated=True)
        assert bridge.has_unevaluated_tail() is False
    finally:
        mon.close()


def test_jev_model_integrity_accepts_part_safetensors_shard(tmp_path: Path):
    """Verify get_jev_model_asset() accepts FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny's part-00001.safetensors."""
    import json
    from app.services.asr.model_capabilities import get_jev_model_asset
    from app.utils.model_loader import ModelIntegritySpec, _check_model_integrity_spec

    asset = get_jev_model_asset()
    model_dir = tmp_path / "Qwen-Audio-3.1-Jev-Tiny"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"qwen_audio_jev"}', encoding="utf-8")
    (model_dir / "mel_filters.npz").write_bytes(b"mel")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"audio_encoder.weight": "part-00001.safetensors"}}),
        encoding="utf-8",
    )
    shard = model_dir / "part-00001.safetensors"
    shard.write_bytes(b"x" * 1024)

    spec = ModelIntegritySpec(
        description=asset.description,
        path=model_dir,
        required_patterns=asset.required_patterns,
        alternative_required_patterns=asset.alternative_required_patterns,
        min_total_size_bytes=512,
    )
    assert _check_model_integrity_spec(spec)["ok"] is True

    # Removing the indexed shard must fail integrity check
    shard.unlink()
    assert _check_model_integrity_spec(spec)["ok"] is False


def test_jev_server_imports_without_httpx():
    """Isolated /opt/venv-jev must import app.services.jev.server without httpx installed."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['httpx'] = None; "
        "import app.services.jev.server as s; "
        "assert callable(s.create_app)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Importing jev.server failed without httpx:\n{res.stderr}"


def test_jev_engine_disables_hub_kernels_for_offline_mode():
    """Verify JevEngine.load passes use_kernels=False and local_files_only=True."""
    src = Path("app/services/jev/engine.py").read_text(encoding="utf-8")
    assert "use_kernels=False" in src
    assert "local_files_only=True" in src


def test_monitor_demo_routes_offline_and_xss_hygiene():
    """Verify /monitor-demo static routes, air-gapped offline compliance, and zero innerHTML."""
    from fastapi import FastAPI
    from app.api.v1.demo import router as demo_router

    app = FastAPI()
    app.include_router(demo_router)
    with TestClient(app) as client:
        r_html = client.get("/monitor-demo")
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers["content-type"]
        assert "no-cache" in r_html.headers.get("cache-control", "")
        assert "智能语音实时监测与风险研判台" in r_html.text

        r_slash = client.get("/monitor-demo/", follow_redirects=False)
        assert r_slash.status_code == 307
        assert r_slash.headers["location"] == "../monitor-demo"

        for route, ctype in [
            ("/monitor-demo/app.css", "text/css"),
            ("/monitor-demo/audio-streamer.js", "text/javascript"),
            ("/monitor-demo/ui.js", "text/javascript"),
            ("/monitor-demo/app.js", "text/javascript"),
            ("/monitor-demo/helpers.js", "text/javascript"),
            ("/monitor-demo/pipeline.js", "text/javascript"),
            ("/monitor-demo/tts-voices.js", "text/javascript"),
            ("/monitor-demo/tools.js", "text/javascript"),
        ]:
            resp = client.get(route)
            assert resp.status_code == 200
            assert ctype in resp.headers["content-type"]
            assert "no-cache" in resp.headers.get("cache-control", "")

        assert client.get("/monitor-demo/nonexistent.js").status_code == 404

    forbidden_external = ("https://cdn", "http://cdn", "fonts.googleapis.com", "unpkg.com", "jsdelivr.net")
    for rel in (
        "app/static/monitor_demo.html",
        "app/static/monitor_demo.css",
        "app/static/monitor_audio_streamer.js",
        "app/static/monitor_demo_ui.js",
        "app/static/monitor_demo.js",
        "app/static/monitor_demo_helpers.js",
        "app/static/monitor_demo_pipeline.js",
        "app/static/monitor_demo_tts_voices.js",
        "app/static/monitor_demo_tools.js",
    ):
        text = Path(rel).read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 450, f"{rel} exceeds 450 lines"
        for host in forbidden_external:
            assert host not in text, f"External CDN {host} found in {rel}"
        if rel.endswith(".js"):
            assert "innerHTML" not in text, f"innerHTML forbidden in {rel}"
    streamer_js = Path("app/static/monitor_audio_streamer.js").read_text(encoding="utf-8")
    assert "ctx.audioWorklet" in streamer_js and "createScriptProcessor" in streamer_js

    from app.services.jev import JEV_PRESETS
    from app.services.monitor.seed_keywords import DEFAULT_SEED_KEYWORDS

    helpers_js = Path("app/static/monitor_demo_helpers.js").read_text(encoding="utf-8")
    tools_js = Path("app/static/monitor_demo_tools.js").read_text(encoding="utf-8")
    for preset_id in JEV_PRESETS:
        assert f"{preset_id}:" in helpers_js, f"Missing Chinese label for JEV preset {preset_id}"
    for cat in {item["category"] for item in DEFAULT_SEED_KEYWORDS}:
        assert f"{cat}:" in helpers_js, f"Missing Chinese label for category {cat}"
    assert "JEV_PRESET_CN" in tools_js and "cnLabel(JEV_PRESET_CN" in tools_js

    # Verify Tab 1 speaker diarization status badge + MicStreamer graceful stop flush
    from app.utils.speaker_diarizer import SpeakerDiarizer

    assert SpeakerDiarizer().is_ready is False
    demo_html = Path("app/static/monitor_demo.html").read_text(encoding="utf-8")
    demo_ui = Path("app/static/monitor_demo_ui.js").read_text(encoding="utf-8")
    assert "spkStatusBadge" in demo_html
    assert "setSpeakerDiarizationStatus" in demo_ui
    assert "setSpeakerDiarizationStatus" in Path("app/static/monitor_demo.js").read_text(encoding="utf-8")
    assert "_flushAndEmitStopped" in streamer_js


def test_low_clarity_near_far_talk_suppresses_false_positives_and_llm_hallucination(tmp_path: Path):
    """Replay real measured intercom false positives vs genuine shouting & verify anti-hallucination."""
    from app.services.monitor.fusion import evaluate_risk, review_with_llm
    from app.services.translation import TranslationService, reset_translation_service_for_tests

    # 1) Exact measured profile of low-clarity near/far intercom talk (demo-my6vq5gw & demo-my6vo2tl)
    intercom_acoustic = {
        "rms_db": -21.0,
        "peak_db": -4.6,
        "p98_db": -12.5,
        "noise_floor_db": -31.0,
        "estimated_snr_db": 15.0,
        "hf_energy_ratio": 0.0,
        "low_clarity_audio": True,
        "anomalies": [],
    }
    intercom_jev = {
        "conflict_shout": {"task": "noul", "label": "yes", "yes_prob": 0.96},
        "whisper_covert": {"task": "noul", "label": "yes", "yes_prob": 0.72},
        "abnormal_sound": {"task": "noul", "label": "yes", "yes_prob": 0.78},
        "emotion_state": {"task": "choice", "label": "calm", "confidence": 0.50},
    }
    base = evaluate_risk(keyword_hits=[], jev_results=intercom_jev, acoustic_features=intercom_acoustic, text="")
    assert base["risk_level"] in {"none", "low"}, f"Low-clarity intercom talk must not alert: {base}"

    # 2) Even if LLM hallucinates CRITICAL 95 + violence_escape on empty text, guardrail blocks escalation
    class _HallucinatingLLM:
        is_configured = True

        async def complete_json(self, **kwargs):
            return {
                "confirmed": True,
                "is_false_positive": False,
                "adjusted_risk_level": "critical",
                "adjusted_risk_score": 95.0,
                "implicit_categories": ["violence_escape", "collusion"],
                "rationale": "hallucinated escalation",
            }

        async def aclose(self):
            return None

    reset_translation_service_for_tests(TranslationService(provider=_HallucinatingLLM()))
    try:
        updated, meta = asyncio.run(
            review_with_llm(
                text="",
                keyword_hits=[],
                jev_results=intercom_jev,
                acoustic_features=intercom_acoustic,
                base_assessment=base,
            )
        )
        assert updated["risk_level"] == base["risk_level"]
        assert updated["risk_score"] <= base["risk_score"]
        assert "violence_escape" not in updated["categories"]
        assert "collusion" not in updated["categories"]
    finally:
        reset_translation_service_for_tests(None)

    # 3) Genuine loud shouting (live-rt-risk-01 profile, even without keywords) must still alert HIGH!
    loud_shout_acoustic = {
        "rms_db": -13.9,
        "peak_db": -0.1,
        "p98_db": -8.7,
        "noise_floor_db": -35.2,
        "estimated_snr_db": 25.0,
        "hf_energy_ratio": 0.0,
        "low_clarity_audio": False,
        "anomalies": [],
    }
    loud_shout_jev = {
        "conflict_shout": {"task": "noul", "label": "yes", "yes_prob": 0.98},
        "emotion_state": {"task": "choice", "label": "angry", "confidence": 0.96},
    }
    real_risk = evaluate_risk(keyword_hits=[], jev_results=loud_shout_jev, acoustic_features=loud_shout_acoustic)
    assert real_risk["risk_level"] in {"high", "critical"}, f"Real loud shouting must still alert: {real_risk}"

    # 4) Rolling transcript window + session-wide cooldown in RealtimeMonitorBridge
    mon = MonitorService(db_path=str(tmp_path / "mon_cd.db"), storage_dir=str(tmp_path / "al_cd"), seed_defaults=True)
    try:
        bridge = mon.create_realtime_bridge(session_id="sess-cd", cooldown_sec=15.0)
        bridge.feed_audio(b"\x00" * (16000 * 2 * 4))
        bridge.scan_delta("今天下午正常谈话没有问题")
        bridge.finalize_utterance()
        # After finalize_utterance() clears _utterance_text, recent_transcript still returns spoken context!
        assert "正常谈话" in bridge.recent_transcript(0.0, 5.0)
        # Session-wide cooldown suppresses repeated alerts even if categories mutate
        assert bridge._should_emit_alert("medium", ["conflict"]) is True
        assert bridge._should_emit_alert("medium", ["conflict", "abnormal_sound"]) is False
        assert bridge._should_emit_alert("high", ["conflict"]) is True  # escalation allowed
    finally:
        mon.close()


def test_quiet_speaker_agc_and_soft_probability_diarization():
    """Verify AGC boosts quiet speech without touching silence and soft speaker probs are recovered."""
    import torch
    from app.services.realtime.speakers import SpeakerStream
    from app.utils.diarization_audio import (
        level_audio_for_diarization,
        supplement_soft_speaker_segments,
    )

    sr = 16000
    # 1) Pure silence stays exact zeros
    zeros = np.zeros(sr, dtype=np.float32)
    assert np.allclose(level_audio_for_diarization(zeros, sr), 0.0)

    # 2) Quiet -35 dB sine wave is boosted >3x without clipping and preserves sign
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    quiet = (np.sin(2.0 * np.pi * 300.0 * t) * 0.018).astype(np.float32)
    leveled = level_audio_for_diarization(quiet, sr)
    assert float(np.sqrt(np.mean(leveled ** 2))) > float(np.sqrt(np.mean(quiet ** 2))) * 3.0
    assert float(np.max(np.abs(leveled))) <= 0.98

    # 3) Soft-segment recovery recovers distinct quiet speaker (0.34 vs 0.02) and ignores tied 0.5 mocks
    probs = np.full((100, 8), 0.02, dtype=np.float32)
    probs[20:70, 2] = 0.34
    recovered = supplement_soft_speaker_segments([], probs, frame_seconds=0.01, duration=1.0)
    assert len(recovered) == 1 and recovered[0]["Speaker"] == 2
    assert recovered[0]["Start"] == pytest.approx(0.2, abs=0.02)
    assert recovered[0]["End"] == pytest.approx(0.7, abs=0.02)

    tied_mock = np.full((100, 8), 0.5, dtype=np.float32)
    assert supplement_soft_speaker_segments([], tied_mock, frame_seconds=0.01, duration=1.0) == []

    # 4) Realtime SpeakerStream labels soft utterance (~0.32 sigmoid on col 1) as 说话人1
    class _SoftProc:
        num_samples_first_audio_chunk = 16000
        num_samples_per_audio_chunk = 16000
        feature_extractor = SimpleNamespace(win_length=400)

        def audio_chunk_start(self, frame):
            return frame * 160

        def __call__(self, audio, **_):
            frames = len(audio) // 160
            logits = torch.full((1, frames, 8), -4.0)
            logits[0, :, 1] = -0.75  # sigmoid(-0.75) ~= 0.32
            return SimpleNamespace(to=lambda *a, **k: {"logits": logits})

    class _SoftModel:
        device, dtype = "cpu", torch.float32

        def __call__(self, logits, speaker_cache):
            return SimpleNamespace(logits=logits, speaker_cache=1)

    diarizer = SimpleNamespace(streaming_parts=lambda: (_SoftModel(), _SoftProc()))
    with patch("app.services.realtime.speakers.get_speaker_diarizer", return_value=diarizer):
        stream = SpeakerStream()
    pcm_q = (np.clip(quiet, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    stream.feed(pcm_q)
    stream.utterance(0, 0, 1000)
    stream.ended = True
    events = asyncio.run(stream.advance())
    assert events == [{"utterance": 0, "speaker": "说话人1"}]


def test_prison_multi_scenario_keywords_auto_upgrade_and_homophone_safety(tmp_path: Path):
    """Verify existing DB upgrades to 210+ prison terms without overwriting user edits or homophone FPs."""
    from app.services.monitor import KeywordDetector, SQLiteMonitorStore

    store = SQLiteMonitorStore(str(tmp_path / "upgrade.db"))
    try:
        # Simulate pre-existing DB with custom disabled word + custom extra word
        store.upsert_keyword(word="自杀", category="self_harm", severity="critical", match_mode="both", enabled=False)
        store.upsert_keyword(word="自定义暗号", category="custom", severity="high", match_mode="exact", enabled=True)

        detector = KeywordDetector(store, seed_defaults=True)
        assert detector.keyword_count >= 210

        # Existing disabled record must NOT be overwritten by seed_missing
        all_rows = {r.word: r for r in store.list_keywords(enabled_only=False, limit=1000)}
        assert all_rows["自杀"].enabled is False
        assert "自定义暗号" in all_rows

        # Everyday sentences with toneless-pinyin neighbors must produce 0 false positives
        benign = "收集先进经验，上调任职名单，胸怀抱负，按时参加学习活动"
        assert detector.scan(benign, enable_pinyin=True) == []

        # Multi-scenario prison risk sentences must hit accurately
        hits_dorm = detector.scan("不交保护费的话，今天夜里收拾你", enable_pinyin=True)
        assert any(h["category"] == "dorm_bullying" for h in hits_dorm)
        hits_call = detector.scan("咱们统一口径，赶紧把账本烧掉账本", enable_pinyin=True)
        assert any(h["category"] == "collusion" for h in hits_call)
        hits_fam = detector.scan("法院查封了房子，我要离婚", enable_pinyin=True)
        assert any(h["category"] == "family_crisis" for h in hits_fam)
    finally:
        store.close()


def test_realtime_long_context_patrol_and_silence_jev_skip(tmp_path: Path):
    """Verify silent windows skip GPU Jev and 90s rolling transcript triggers calm implicit threat patrol."""
    from app.services.translation import TranslationService, reset_translation_service_for_tests

    class _CountingJevClient:
        is_configured = True

        def __init__(self) -> None:
            self.calls = 0

        async def health(self):
            return {"ready": True, "configured": True}

        async def decide_pcm(self, **kwargs):
            self.calls += 1
            return {"model": "qwen-audio-3.1-jev-tiny", "elapsed_ms": 5.0, "results": {}}

        async def aclose(self):
            return None

    class _VeiledCollusionLLM:
        is_configured = True

        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def complete_json(self, *, system_prompt: str, user_prompt: str, max_tokens: int = 512):
            self.prompts.append(user_prompt)
            return {
                "confirmed": True,
                "is_false_positive": False,
                "adjusted_risk_level": "high",
                "adjusted_risk_score": 76.0,
                "implicit_categories": ["collusion"],
                "rationale": "90秒上下文显示隐晦交代销毁床底铁盒物证",
            }

        async def aclose(self):
            return None

    jev_client = _CountingJevClient()
    llm_provider = _VeiledCollusionLLM()
    mon = MonitorService(db_path=str(tmp_path / "mon_patrol.db"), storage_dir=str(tmp_path / "al_patrol"), seed_defaults=True)
    reset_jev_service_for_tests(JevService(client=jev_client))
    reset_translation_service_for_tests(TranslationService(provider=llm_provider))
    try:
        bridge = mon.create_realtime_bridge(
            session_id="sess-patrol",
            enable_keywords=True,
            enable_jev=True,
            enable_llm_review=True,
            alert_threshold="medium",
        )
        # 1) Pure silence window skips GPU Jev call completely
        silent_pcm = b"\x00" * (16000 * 2 * 2)
        bridge.feed_audio(silent_pcm)
        asyncio.run(bridge.evaluate_window(pcm_bytes=silent_pcm, trigger="periodic"))
        assert jev_client.calls == 0

        # 2) Calm keyword-free multi-turn veiled collusion (>=35 chars) triggers 90s long-context LLM patrol
        active_pcm = (np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 2.0, 32000, endpoint=False)) * 0.2 * 32767.0).astype("<i2").tobytes()
        bridge.feed_audio(active_pcm)
        bridge.scan_delta("老家院子南边床底那个铁盒子，你明天早点拿去河边处理掉。")
        bridge.finalize_utterance()
        bridge.feed_audio(active_pcm)
        bridge.scan_delta("千万别让外面那帮人翻到里面的东西，记住了吗。")
        _, excerpt, all_hits = bridge.finalize_utterance()
        assert all_hits == []  # zero explicit keywords hit

        events = asyncio.run(
            bridge.evaluate_window(
                pcm_bytes=active_pcm,
                transcript_excerpt=excerpt,
                extra_hits=all_hits,
                trigger="utterance_end",
            )
        )
        assert jev_client.calls == 1
        assert len(llm_provider.prompts) == 1
        assert "老家院子南边床底那个铁盒子" in llm_provider.prompts[0]
        assert any(ev.get("type") == "risk_alert" for ev in events)
    finally:
        reset_jev_service_for_tests(None)
        reset_translation_service_for_tests(None)
        mon.close()


def test_realtime_hotwords_demo_transcode_and_env_lf_hygiene(tmp_path: Path):
    """Verify StreamConfig hotwords, /monitor-demo/transcode-wav cleanup, and .env LF endings."""
    from fastapi import FastAPI
    from pydantic import ValidationError
    from app.api.v1.demo import router as demo_router
    from app.services.realtime.protocol import StreamConfig

    # 1) StreamConfig hotwords (string & list) + global default merge + validation
    c1 = StreamConfig.model_validate({"context": "Languages: zh", "hotwords": "减刑, 假释"})
    assert "减刑, 假释" in c1.upstream_payload()["context"]
    c2 = StreamConfig.model_validate({"hotwords": ["减刑", "保外就医"]})
    assert c2.upstream_payload()["context"] == "减刑, 保外就医"
    with patch.object(settings, "ASR_DEFAULT_HOTWORDS", "监舍,计分考核"):
        merged = StreamConfig.model_validate({"context": "Languages: zh"}).upstream_payload()["context"]
        assert "Languages: zh" in merged and "监舍,计分考核" in merged
    with pytest.raises(ValidationError):
        StreamConfig.model_validate({"language": "Chinese"})
    with pytest.raises(ValidationError):
        StreamConfig.model_validate({"context": "a" * 2000, "hotwords": "b" * 100})

    # 2) /monitor-demo/transcode-wav streams back 16kHz WAV and cleans up all temp files
    temp_dir = tmp_path / "demo_tmp"
    temp_dir.mkdir()
    wav_bytes = _make_wav_bytes(duration_sec=0.5, sr=16000)

    def _fake_convert(in_path: str, out_path: str, target_sr: int = 16000) -> str:
        assert os.path.isfile(in_path)
        assert target_sr == 16000
        Path(out_path).write_bytes(wav_bytes)
        return out_path

    app = FastAPI()
    app.include_router(demo_router)
    with (
        patch.object(settings, "API_KEY", None),
        patch.object(settings, "API_KEYS", {}),
        patch.object(settings, "TEMP_DIR", str(temp_dir)),
        patch("app.api.v1.demo.convert_audio_to_wav", side_effect=_fake_convert),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/monitor-demo/transcode-wav",
            files={"file": ("weird.amr", wav_bytes, "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.content[:4] == b"RIFF"
    assert list(temp_dir.iterdir()) == []

    # 3) .env contains ASR_DEFAULT_HOTWORDS and has pure LF line endings
    env_raw = Path(".env").read_bytes()
    assert b"\r\n" not in env_raw, ".env must use pure LF line endings"
    assert b"ASR_DEFAULT_HOTWORDS=" in env_raw


def test_dual_channel_smoother_scene_profiles_and_speaker_long_context(tmp_path: Path):
    """Verify fast/slow smoother, acoustic_scene normal_speech damping, and speaker-labeled scene LLM review."""
    from app.services.monitor.fusion import evaluate_risk
    from app.services.monitor.smoothing import RealtimeAcousticSmoother
    from app.services.translation import TranslationService, reset_translation_service_for_tests

    # 1) Dual-channel smoother: isolated uncorroborated spike is damped (<0.60); 2nd window confirms; fast-path 0 delay
    smoother = RealtimeAcousticSmoother()
    normal_ac = {"rms_db": -22.0, "peak_db": -6.0}
    w1 = smoother.apply(
        {
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.82},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.80},
        },
        acoustic=normal_ac,
        has_keywords=False,
    )
    assert w1["conflict_shout"]["fast_path"] is False
    assert w1["conflict_shout"]["yes_prob"] < 0.60

    w2 = smoother.apply(
        {
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.85},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.70},
        },
        acoustic=normal_ac,
        has_keywords=False,
    )
    assert w2["conflict_shout"]["consecutive_windows"] == 2
    assert w2["conflict_shout"]["yes_prob"] >= 0.72

    fast = smoother.apply(
        {
            "distress_cry": {"id": "distress_cry", "task": "noul", "label": "yes", "yes_prob": 0.90},
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.94},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "angry", "confidence": 0.92},
        },
        acoustic={"rms_db": -13.5, "peak_db": -0.5},
        has_keywords=False,
    )
    assert fast["distress_cry"]["fast_path"] is True
    assert fast["distress_cry"]["yes_prob"] == pytest.approx(0.90)
    assert fast["conflict_shout"]["fast_path"] is True
    assert fast["conflict_shout"]["yes_prob"] == pytest.approx(0.94)

    # 2) acoustic_scene == normal_speech damps overconfident noul drift on normal volume
    calm_res = evaluate_risk(
        keyword_hits=[],
        jev_results={
            "acoustic_scene": {"id": "acoustic_scene", "task": "choice", "label": "normal_speech", "confidence": 0.65},
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.96},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.85},
        },
        acoustic_features={"rms_db": -21.0, "peak_db": -5.0, "low_clarity_audio": False, "anomalies": []},
        scene="interview",
    )
    assert calm_res["risk_level"] in {"none", "low"}, f"normal_speech must damp false drift: {calm_res}"

    # 3) Speaker-attributed 90s long context + interview scene prompt guidance
    captured: list[tuple[str, str]] = []

    class _CaptureLLM:
        is_configured = True

        async def complete_json(self, *, system_prompt: str, user_prompt: str, max_tokens: int = 512):
            captured.append((system_prompt, user_prompt))
            return {
                "confirmed": False,
                "is_false_positive": True,
                "adjusted_risk_level": "none",
                "adjusted_risk_score": 5.0,
                "implicit_categories": [],
                "rationale": "民警宣教引用监规",
            }

        async def aclose(self):
            return None

    mon = MonitorService(db_path=str(tmp_path / "mon_sc.db"), storage_dir=str(tmp_path / "al_sc"), seed_defaults=True)
    reset_translation_service_for_tests(TranslationService(provider=_CaptureLLM()))
    try:
        bridge = mon.create_realtime_bridge(
            session_id="sess-scene",
            scene="interview",
            enable_keywords=True,
            enable_jev=False,
            enable_llm_review=True,
        )
        pcm = (np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 2.0, 32000, endpoint=False)) * 0.2 * 32767.0).astype("<i2").tobytes()
        bridge.feed_audio(pcm)
        bridge.scan_delta("监规明确严禁任何违法违纪行为。")
        _, ex1, h1 = bridge.finalize_utterance(utterance_idx=0)
        bridge.attach_speaker(0, "说话人1")

        bridge.feed_audio(pcm)
        bridge.scan_delta("知道了警官，我会认真遵守规章制度的。")
        _, ex2, h2 = bridge.finalize_utterance(utterance_idx=1)
        bridge.attach_speaker(1, "说话人2")

        ctx = bridge.recent_transcript(0.0, 4.0, long_context=True)
        assert "[说话人1]:" in ctx and "[说话人2]:" in ctx

        asyncio.run(bridge.evaluate_window(pcm_bytes=pcm, transcript_excerpt=ex2, extra_hits=h2, trigger="utterance_end"))
        assert len(captured) == 1
        assert "民警个别谈话" in captured[0][0]
        assert "[说话人1]:" in captured[0][1]
    finally:
        reset_translation_service_for_tests(None)
        mon.close()


def test_acoustic_physical_calibration_features_and_55hz_hum_filter():
    """Verify objective transient impact, LF blow features, and 55Hz/50Hz hum removal."""
    from app.services.jev.engine import _remove_dc_and_mains_hum
    from app.services.monitor.acoustic import extract_acoustic_features

    sr = 16000
    # 1) Silence-to-speech onset (0.5s zeros -> 1.5s smooth 400Hz tone at -20 dB) must NOT trigger impact/blow
    t_speech = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
    onset = np.concatenate([
        np.zeros(int(sr * 0.5), dtype=np.float32),
        (np.sin(2.0 * np.pi * 400.0 * t_speech) * 0.14).astype(np.float32),
    ])
    f_onset = extract_acoustic_features(onset, sr)
    assert f_onset["transient_impact_detected"] is False
    assert f_onset["mic_blow_detected"] is False

    # 2) Sharp percussive table-slam impulse (15ms peak at 0.95 over -28 dB background)
    t_2s = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    slam = (np.sin(2.0 * np.pi * 400.0 * t_2s) * 0.05).astype(np.float32)
    slam[int(sr * 1.0) : int(sr * 1.0) + int(sr * 0.015)] = 0.95
    f_slam = extract_acoustic_features(slam, sr)
    assert f_slam["crest_db"] >= 15.5
    assert f_slam["transient_attack_db"] >= 14.0
    assert f_slam["transient_impact_detected"] is True

    # 3) Loud 80Hz mic-blow rumble (amp 0.35 -> peak ~ -9.1 dB >= -14 dB)
    blow = (np.sin(2.0 * np.pi * 80.0 * t_2s) * 0.35).astype(np.float32)
    f_blow = extract_acoustic_features(blow, sr)
    assert f_blow["lf_rumble_ratio"] >= 0.38
    assert f_blow["mic_blow_detected"] is True

    # 4) Quiet 50Hz electrical hum (amp 0.05 -> peak ~ -26 dB < -14 dB) must NOT trigger blow
    quiet_hum = (np.sin(2.0 * np.pi * 50.0 * t_2s) * 0.05).astype(np.float32)
    f_hum = extract_acoustic_features(quiet_hum, sr)
    assert f_hum["mic_blow_detected"] is False

    # 5) 55Hz HPF + 50Hz notch strips DC + 50Hz (>15 dB drop) while keeping >=100Hz vocals (<1 dB loss)
    dc_hum = (0.25 + 0.30 * np.sin(2.0 * np.pi * 50.0 * t_2s)).astype(np.float32)
    filtered_hum = _remove_dc_and_mains_hum(dc_hum, sr)
    settle = int(sr * 0.2)
    in_rms = float(np.sqrt(np.mean(dc_hum[settle:] ** 2)))
    out_rms = float(np.sqrt(np.mean(filtered_hum[settle:] ** 2)))
    assert 20.0 * np.log10(in_rms / max(out_rms, 1e-6)) > 15.0

    for freq, max_loss_db in ((400.0, 0.5), (100.0, 1.0)):
        sig = (0.30 * np.sin(2.0 * np.pi * freq * t_2s)).astype(np.float32)
        out = _remove_dc_and_mains_hum(sig, sr)
        loss_db = 20.0 * np.log10(
            float(np.sqrt(np.mean(sig[settle:] ** 2)))
            / max(float(np.sqrt(np.mean(out[settle:] ** 2))), 1e-6)
        )
        assert loss_db < max_loss_db, f"{freq}Hz loss {loss_db:.2f} dB >= {max_loss_db}"


def test_session_adaptive_baseline_and_per_dimension_physical_calibration():
    """Verify session rolling loudness baseline and per-dimension physical cross-calibration."""
    from app.services.monitor.smoothing import RealtimeAcousticSmoother

    # 1) Naturally loud near-field calm speaker (-15.5 dB steady) does NOT false-trigger shouting
    sm_loud = RealtimeAcousticSmoother()
    for _ in range(3):
        sm_loud.apply(
            {
                "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.10},
                "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.85},
            },
            acoustic={"rms_db": -15.5, "peak_db": -2.5, "silence_ratio": 0.1},
            has_keywords=False,
        )
    ac_steady = {"rms_db": -15.3, "peak_db": -2.4, "silence_ratio": 0.1}
    res_steady = sm_loud.apply(
        {
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.85},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.85},
        },
        acoustic=ac_steady,
        has_keywords=False,
    )
    assert ac_steady["session_baseline_rms_db"] == pytest.approx(-15.5, abs=0.1)
    assert res_steady["conflict_shout"]["fast_path"] is False
    assert res_steady["conflict_shout"]["yes_prob"] < 0.55

    # 2) Normal speaker (-24 dB) who suddenly shouts (+7.5 dB surge to -16.5 dB, angry) triggers fast-path
    sm = RealtimeAcousticSmoother()
    for _ in range(3):
        sm.apply(
            {
                "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.10},
                "whisper_covert": {"id": "whisper_covert", "task": "noul", "label": "yes", "yes_prob": 0.10},
                "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.85},
            },
            acoustic={"rms_db": -24.0, "peak_db": -8.0, "silence_ratio": 0.15},
            has_keywords=False,
        )

    ac_surge = {"rms_db": -16.5, "peak_db": -1.5, "silence_ratio": 0.1}
    res_surge = sm.apply(
        {
            "conflict_shout": {"id": "conflict_shout", "task": "noul", "label": "yes", "yes_prob": 0.92},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "angry", "confidence": 0.90},
        },
        acoustic=ac_surge,
        has_keywords=False,
    )
    assert ac_surge["relative_rms_delta_db"] == pytest.approx(7.5, abs=0.1)
    assert res_surge["conflict_shout"]["fast_path"] is True
    assert res_surge["conflict_shout"]["yes_prob"] == pytest.approx(0.92)

    # 3) Whisper: steady -24 dB far-field talk is damped, whereas sudden -8 dB drop triggers fast-path
    res_far = sm.apply(
        {
            "whisper_covert": {"id": "whisper_covert", "task": "noul", "label": "yes", "yes_prob": 0.82},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.70},
        },
        acoustic={"rms_db": -24.0, "peak_db": -8.0, "silence_ratio": 0.15},
        has_keywords=False,
    )
    assert res_far["whisper_covert"]["fast_path"] is False
    assert res_far["whisper_covert"]["yes_prob"] < 0.55

    res_whisp = sm.apply(
        {
            "whisper_covert": {"id": "whisper_covert", "task": "noul", "label": "yes", "yes_prob": 0.90},
            "emotion_state": {"id": "emotion_state", "task": "choice", "label": "calm", "confidence": 0.70},
        },
        acoustic={"rms_db": -32.0, "peak_db": -16.0, "silence_ratio": 0.25},
        has_keywords=False,
    )
    assert res_whisp["whisper_covert"]["fast_path"] is True
    assert res_whisp["whisper_covert"]["yes_prob"] == pytest.approx(0.90)

    # 4) Abnormal sound & tamper_masking physical cross-calibration
    res_impact = sm.apply(
        {"abnormal_sound": {"id": "abnormal_sound", "task": "noul", "label": "yes", "yes_prob": 0.80}},
        acoustic={"rms_db": -22.0, "peak_db": -1.5, "transient_impact_detected": True},
        has_keywords=False,
    )
    assert res_impact["abnormal_sound"]["fast_path"] is True
    res_no_impact = sm.apply(
        {"abnormal_sound": {"id": "abnormal_sound", "task": "noul", "label": "yes", "yes_prob": 0.78}},
        acoustic={"rms_db": -24.0, "peak_db": -12.0, "transient_impact_detected": False},
        has_keywords=False,
    )
    assert res_no_impact["abnormal_sound"]["fast_path"] is False
    assert res_no_impact["abnormal_sound"]["calibrated_yes_prob"] < 0.50

    res_blow = sm.apply(
        {"tamper_masking": {"id": "tamper_masking", "task": "noul", "label": "yes", "yes_prob": 0.78}},
        acoustic={"rms_db": -20.0, "peak_db": -6.0, "mic_blow_detected": True, "lf_rumble_ratio": 0.52},
        has_keywords=False,
    )
    assert res_blow["tamper_masking"]["fast_path"] is True
    res_no_blow = sm.apply(
        {
            "tamper_masking": {"id": "tamper_masking", "task": "noul", "label": "yes", "yes_prob": 0.76},
            "audio_quality": {"id": "audio_quality", "task": "score", "score": 4.0},
        },
        acoustic={"rms_db": -24.0, "peak_db": -8.0, "mic_blow_detected": False, "lf_rumble_ratio": 0.12, "clipping_ratio": 0.0},
        has_keywords=False,
    )
    assert res_no_blow["tamper_masking"]["fast_path"] is False
    assert res_no_blow["tamper_masking"]["calibrated_yes_prob"] < 0.52


def test_cross_module_bugfix_regressions():
    """Cross-module regression gates for aggregation, async scene propagation, fusion protection, LLM whitelist, and frontend FSM."""
    from app.services.monitor.fusion import evaluate_risk
    from app.services.monitor.llm_review import _apply_llm_review
    from app.services.monitor.seed_keywords import DEFAULT_SEED_KEYWORDS
    from app.services.monitor.smoothing import RealtimeAcousticSmoother
    from app.services.monitor.windows import aggregate_jev_windows

    # 1) Multi-window aggregation keeps acoustic_scene risk above high-confidence normal_speech
    agg = aggregate_jev_windows(
        [
            {
                "results": {
                    "acoustic_scene": {"task": "choice", "label": "normal_speech", "confidence": 0.99},
                    "emotion_state": {"task": "choice", "label": "calm", "confidence": 0.99},
                }
            },
            {
                "results": {
                    "acoustic_scene": {"task": "choice", "label": "shouting_conflict", "confidence": 0.78},
                    "emotion_state": {"task": "choice", "label": "angry", "confidence": 0.75},
                }
            },
            {
                "results": {
                    "acoustic_scene": {"task": "choice", "label": "crying_distress", "confidence": 0.72},
                }
            },
        ]
    )
    assert agg["acoustic_scene"]["label"] == "crying_distress"
    assert agg["emotion_state"]["label"] == "angry"

    # 2) Async job runner forwards monitor_scene to run_post_asr_pipeline
    mgr_src = Path("app/services/jobs/manager.py").read_text(encoding="utf-8")
    assert 'monitor_scene=str(pipeline_cfg.get("monitor_scene")' in mgr_src

    # 3) Chained smoother -> fusion: physically verified impact / mic_blow / whisper_drop survive normal_speech
    sm = RealtimeAcousticSmoother()
    for _ in range(3):
        sm.apply(
            {"whisper_covert": {"id": "whisper_covert", "task": "noul", "label": "yes", "yes_prob": 0.1}},
            acoustic={"rms_db": -20.0, "peak_db": -6.0, "silence_ratio": 0.1},
            has_keywords=False,
        )

    ac_impact = {"rms_db": -22.0, "peak_db": -1.5, "transient_impact_detected": True}
    jev_impact = sm.apply(
        {
            "acoustic_scene": {"id": "acoustic_scene", "task": "choice", "label": "normal_speech", "confidence": 0.72},
            "abnormal_sound": {"id": "abnormal_sound", "task": "noul", "label": "yes", "yes_prob": 0.85},
        },
        acoustic=ac_impact,
        has_keywords=False,
    )
    r_impact = evaluate_risk(keyword_hits=[], jev_results=jev_impact, acoustic_features=ac_impact)
    assert r_impact["risk_level"] in {"medium", "high", "critical"}, r_impact

    ac_blow = {"rms_db": -21.0, "peak_db": -5.0, "mic_blow_detected": True, "lf_rumble_ratio": 0.55}
    jev_blow = sm.apply(
        {
            "acoustic_scene": {"id": "acoustic_scene", "task": "choice", "label": "normal_speech", "confidence": 0.72},
            "tamper_masking": {"id": "tamper_masking", "task": "noul", "label": "yes", "yes_prob": 0.82},
        },
        acoustic=ac_blow,
        has_keywords=False,
    )
    r_blow = evaluate_risk(keyword_hits=[], jev_results=jev_blow, acoustic_features=ac_blow)
    assert r_blow["risk_level"] in {"medium", "high", "critical"}, r_blow

    ac_whisp = {"rms_db": -29.0, "peak_db": -15.0, "silence_ratio": 0.2, "low_clarity_audio": False}
    jev_whisp = sm.apply(
        {
            "acoustic_scene": {"id": "acoustic_scene", "task": "choice", "label": "normal_speech", "confidence": 0.72},
            "whisper_covert": {"id": "whisper_covert", "task": "noul", "label": "yes", "yes_prob": 0.90},
        },
        acoustic=ac_whisp,
        has_keywords=False,
    )
    r_whisp = evaluate_risk(keyword_hits=[], jev_results=jev_whisp, acoustic_features=ac_whisp)
    assert r_whisp["risk_level"] in {"medium", "high", "critical"}, r_whisp

    # 4) LLM guardrail includes all seed categories & strips unverified categories when blocked
    from app.services.monitor.llm_review import _TEXTUAL_IMPLICIT_CATS

    seed_cats = {k["category"] for k in DEFAULT_SEED_KEYWORDS}
    assert seed_cats.issubset(_TEXTUAL_IMPLICIT_CATS)

    base = {"risk_score": 10.0, "risk_level": "none", "categories": [], "reasons": []}
    allowed_up, _ = _apply_llm_review(
        base,
        {
            "confirmed": True,
            "is_false_positive": False,
            "adjusted_risk_level": "high",
            "adjusted_risk_score": 72.0,
            "implicit_categories": ["dorm_bullying"],
            "rationale": "明确的监舍索要保护费欺凌语义",
        },
        snippet="把生活费全部交出来，不然今天夜里肯定收拾你",
        keyword_hits=[],
        acoustic_features={"low_clarity_audio": True},
    )
    assert allowed_up["risk_level"] == "high"
    assert "dorm_bullying" in allowed_up["categories"]

    blocked_up, blocked_meta = _apply_llm_review(
        base,
        {
            "confirmed": True,
            "is_false_positive": False,
            "adjusted_risk_level": "high",
            "adjusted_risk_score": 80.0,
            "implicit_categories": ["conflict"],
            "rationale": "无根据猜测",
        },
        snippet="今天天气还不错大家聊一会",
        keyword_hits=[],
        acoustic_features={"low_clarity_audio": True},
    )
    assert blocked_up["risk_level"] == "none"
    assert blocked_up["categories"] == []
    assert blocked_meta["implicit_categories"] == []

    # 5) Frontend media metadata wait before seek + graceful stop in both file & mic modes
    streamer_js = Path("app/static/monitor_audio_streamer.js").read_text(encoding="utf-8")
    demo_js = Path("app/static/monitor_demo.js").read_text(encoding="utf-8")
    assert "waitAudioMetadata" in streamer_js and "requestStop()" in streamer_js
    assert "stopTimer" in demo_js and "streamer?.requestStop" in demo_js


def test_hotword_echo_guard_scene_context_and_speaker_stability():
    """Verify prompt-echo guard, clean scene hotwords, non-distorting AGC, and max_speakers cap."""
    from unittest.mock import AsyncMock
    import torch
    from app.services.realtime.engine import (
        Model,
        Session,
        _extract_context_terms,
        _is_context_prompt_echo,
    )
    from app.services.realtime.protocol import StreamConfig
    from app.services.realtime.speakers import SpeakerStream
    from app.services.realtime.vad import RMSVADBackend
    from app.utils.diarization_audio import (
        level_audio_for_diarization,
        supplement_soft_speaker_segments,
    )

    # 1) Prompt-echo detection catches verbatim hotword hallucination while allowing real speech
    leaked_hw = "减刑,假释,暂予监外执行,保外就医,余刑,刑期,原判,有期徒刑,无期徒刑,死缓,计分考核,自伤自残"
    terms = _extract_context_terms(f"Languages: zh\n{leaked_hw}")
    assert _is_context_prompt_echo(leaked_hw, f"Languages: zh\n{leaked_hw}", terms) is True
    assert _is_context_prompt_echo("我想申请减刑和假释，请警官帮我看下考核分", leaked_hw, terms) is False

    # 2) Scene-aware hotwords + deduplication: family_call injects zero prison terms; interview omits risk words
    cfg_fam = StreamConfig.model_validate({"context": "Languages: zh", "monitor": {"enabled": True, "scene": "family_call"}})
    fam_ctx = cfg_fam.upstream_payload()["context"]
    assert "减刑" not in fam_ctx and "自伤自残" not in fam_ctx

    cfg_int = StreamConfig.model_validate({"context": "Languages: zh", "monitor": {"enabled": True, "scene": "interview"}})
    int_ctx = cfg_int.upstream_payload()["context"]
    assert "减刑" in int_ctx and "自伤自残" not in int_ctx and "串供" not in int_ctx

    with patch.object(settings, "ASR_DEFAULT_HOTWORDS", "减刑,假释,监舍"):
        dedup_ctx = StreamConfig.model_validate({"hotwords": "减刑, 假释"}).upstream_payload()["context"]
        assert dedup_ctx.count("减刑") == 1 and "监舍" in dedup_ctx

    # 3) Model.push suppresses prompt echo and tracks speech_start_samples accurately
    m = Model.__new__(Model)
    m.tokenizer = SimpleNamespace(encode=lambda s, **_: list(s), decode=lambda ids: "".join(ids))
    m.sampling = {n: n for n in range(4, 129)}
    echo_outputs = iter([f"language Chinese<asr_text>{leaked_hw}|", f"{leaked_hw}|"])

    async def echo_gen(*args, **kwargs):
        yield SimpleNamespace(outputs=[SimpleNamespace(text=next(echo_outputs), finish_reason="stop")])

    m.engine = SimpleNamespace(generate=echo_gen, abort=AsyncMock())
    sess = Session("prompt", vad=RMSVADBackend(rms_threshold=0.05, min_silence_ms=320), raw_context=leaked_hw)
    assert asyncio.run(m.push(sess, np.zeros(5120, dtype=np.float32))) == ""
    assert asyncio.run(m.push(sess, np.full(5120, 0.2, dtype=np.float32))) == ""
    assert sess.text == ""
    assert sess.speech_start_samples is not None and sess.speech_start_samples > 0

    # 4) AGC preserves already-audible -17dB speech without tanh saturation
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    audible = (np.sin(2.0 * np.pi * 350.0 * t) * 0.20).astype(np.float32)
    leveled_audible = level_audio_for_diarization(audible, sr)
    assert float(np.sqrt(np.mean(leveled_audible ** 2))) == pytest.approx(float(np.sqrt(np.mean(audible ** 2))), rel=0.02)

    # 5) Soft recovery & max_speakers=2 block phantom 说话人3
    probs = np.full((120, 8), 0.02, dtype=np.float32)
    probs[10:40, 0] = 0.85
    probs[50:80, 1] = 0.85
    probs[85:115, 2] = 0.35
    segs = supplement_soft_speaker_segments(
        [{"Start": 0.1, "End": 0.4, "Speaker": 0}, {"Start": 0.5, "End": 0.8, "Speaker": 1}],
        probs,
        frame_seconds=0.01,
        duration=1.2,
    )
    assert all(int(s["Speaker"]) in {0, 1} for s in segs)

    class _FakeDiar:
        def streaming_parts(self):
            return SimpleNamespace(device="cpu", dtype=torch.float32), None

    with patch("app.services.realtime.speakers.get_speaker_diarizer", return_value=_FakeDiar()):
        ss = SpeakerStream(max_speakers=2)
    ss.model = object()
    act = np.full((300, 8), 0.02, dtype=np.float16)
    act[0:80, 0] = 0.90
    act[80:160, 1] = 0.90
    act[160:240, 2] = 0.80  # transient 3rd speaker column
    act[160:240, 0] = 0.30
    ss._activity = act
    assert ss._label(0, 12800) == "说话人1"
    assert ss._label(12800, 25600) == "说话人2"
    assert ss._label(25600, 38400) in {"说话人1", "说话人2"}

    # 6) .env hygiene check
    env_text = Path(".env").read_text(encoding="utf-8")
    assert "REALTIME_VAD_MIN_SILENCE_MS=500" in env_text
    assert "自伤自残" not in env_text and "串供" not in env_text


def test_asr_semantic_text_correction_realtime_and_offline(tmp_path: Path):
    """Verify Qwen3.8-Flash dialogue semantic ASR correction across realtime worker, batch, and config."""
    import json
    from app.services.asr.text_corrector import (
        RealtimeTextCorrectionWorker,
        _is_safe_correction,
        correct_transcript_segments,
        correct_utterance_text,
    )
    from app.services.realtime.protocol import StreamConfig
    from app.services.translation import TranslationService

    class _FakeCorrectionProvider:
        is_configured = True

        def __init__(self, fail: bool = False) -> None:
            self.calls = 0
            self.fail = fail

        async def complete_json(self, *, system_prompt: str, user_prompt: str, max_tokens: int = 512):
            self.calls += 1
            if self.fail:
                raise RuntimeError("LLM timeout")
            payload = json.loads(user_prompt)
            if "items" in payload:
                out = []
                for it in payload["items"]:
                    txt = it["text"]
                    if "中华数据" in txt:
                        txt = txt.replace("中华数据的数", "中华书局的书")
                    elif "陶红锦" in txt:
                        txt = txt.replace("陶红锦", "陶弘景")
                    out.append({"id": it["id"], "corrected": txt})
                return {"items": out}
            txt = payload["text"]
            return {"corrected": txt.replace("中华数据的数", "中华书局的书")}

        async def aclose(self):
            return None

    svc = TranslationService(provider=_FakeCorrectionProvider())
    # 1) Single-utterance correction uses history, skips tiny filler, guards length hallucinations, degrades cleanly
    corr, changed = asyncio.run(
        correct_utterance_text(
            "这是中华数据的数",
            history=["一般都在中华书局的书上面能找着"],
            scene="family_call",
            service=svc,
        )
    )
    assert changed is True and corr == "这是中华书局的书"
    same, changed_tiny = asyncio.run(correct_utterance_text("好的", service=svc))
    assert changed_tiny is False and same == "好的" and svc.provider.calls == 1
    assert _is_safe_correction("陶红锦就是近代的", "这是一段完全无关的特别长的大模型胡乱改写和扩写内容总结如下" * 3) is False

    failing_svc = TranslationService(provider=_FakeCorrectionProvider(fail=True))
    fallback_txt, fallback_changed = asyncio.run(correct_utterance_text("今天吃什么", service=failing_svc))
    assert fallback_changed is False and fallback_txt == "今天吃什么"

    # 2) Batch offline segment correction runs 1 batch call, preserves raw_text, updates full text
    segs = [
        {"id": 0, "text": "一般都在中华书局的书"},
        {"id": 1, "text": "陶红锦就是近代陶红锦住下的书"},
        {"id": 2, "text": "这是中华数据的数"},
    ]
    upd_segs, upd_full, count, degraded = asyncio.run(
        correct_transcript_segments(segs, scene="family_call", service=svc)
    )
    assert degraded is False and count == 2
    assert upd_segs[1]["raw_text"] == "陶红锦就是近代陶红锦住下的书"
    assert "陶弘景" in upd_full and "中华书局的书" in upd_full

    # 3) RealtimeTextCorrectionWorker emits asr_corrected and backfills RealtimeMonitorBridge history
    mon = MonitorService(db_path=str(tmp_path / "mon_tc.db"), storage_dir=str(tmp_path / "al_tc"), seed_defaults=False)
    try:
        bridge = mon.create_realtime_bridge(session_id="sess-tc", scene="family_call", enable_jev=False)
        bridge.scan_delta("这是中华数据的数")
        bridge.finalize_utterance(utterance_idx=0)
        sent_events: list[dict] = []

        async def _send(*ev):
            sent_events.extend(ev)

        worker = RealtimeTextCorrectionWorker(
            scene="family_call",
            on_corrected=bridge.update_utterance_text,
            service=svc,
        )

        async def _run_worker():
            task = asyncio.create_task(worker.run(_send))
            worker.on_delta(0, "这是中华数据的数")
            worker.on_utterance_end(0)
            await worker.flush()
            await task

        asyncio.run(_run_worker())
        assert len(sent_events) == 1
        assert sent_events[0]["type"] == "asr_corrected"
        assert sent_events[0]["text"] == "这是中华书局的书"
        assert "中华书局的书" in bridge.recent_transcript(0.0, 5.0, long_context=True)
    finally:
        mon.close()

    # 4) StreamConfig strips text_correction, jobs/manager forwards enable_text_correction, UI wired safely
    cfg = StreamConfig.model_validate({"context": "Languages: zh", "text_correction": {"enabled": True}})
    assert cfg.upstream_payload() == {"context": "Languages: zh"}
    assert "enable_text_correction" in Path("app/services/jobs/manager.py").read_text(encoding="utf-8")
    assert "cfgCorrect" in Path("app/static/monitor_demo.html").read_text(encoding="utf-8")
    assert "asr_corrected" in Path("app/static/monitor_demo.js").read_text(encoding="utf-8")
    assert "applyCorrectedText" in Path("app/static/monitor_demo_ui.js").read_text(encoding="utf-8")
