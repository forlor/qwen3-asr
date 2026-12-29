"""Stage 3 tests: Voice Library, non-overlapping solo slice extraction, and semantic role ID."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.voices import router as voices_router
from app.services.voices import (
    VoiceService,
    find_best_solo_interval,
    identify_dialogue_roles,
    reset_voice_service_for_tests,
)
from app.utils.speaker_diarizer import DiarizationResult, SpeakerSegment


def _make_speech_like_wav(
    path: Path, *, duration_sec: float = 20.0, sr: int = 16000, channels: int = 1
) -> Path:
    n = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, n, endpoint=False, dtype=np.float32)
    # Modulated tone bursts so SNR/activity metrics see real speech-like dynamics.
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 3.0 * t))
    sig = (0.25 * envelope * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
    if channels == 2:
        sig2 = (0.22 * envelope * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
        stereo = np.stack([sig, sig2], axis=1)
        sf.write(str(path), stereo, sr, subtype="PCM_16")
    else:
        sf.write(str(path), sig, sr, subtype="PCM_16")
    return path


def test_find_best_solo_interval_avoids_overlapping_speech():
    sr = 16000
    duration_sec = 25.0
    frame_sec = 0.01
    n_frames = int(duration_sec / frame_sec)
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    audio = (0.2 * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    probs = np.zeros((n_frames, 8), dtype=np.float32)
    # Speaker 0 speaks 0-8s cleanly, overlaps with Speaker 1 from 8-12s.
    probs[0:800, 0] = 0.95
    probs[800:1200, 0] = 0.92
    probs[800:1200, 1] = 0.90  # overlap!
    # Speaker 1 speaks cleanly from 13-21s (8 seconds solo!).
    probs[1300:2100, 1] = 0.94

    solo0 = find_best_solo_interval(
        probabilities=probs,
        frame_seconds=frame_sec,
        speaker_col=0,
        audio=audio,
        sample_rate=sr,
    )
    assert solo0 is not None
    assert solo0.end_sec <= 8.05
    assert solo0.duration_sec >= 5.0
    assert solo0.max_other_prob <= 0.10

    solo1 = find_best_solo_interval(
        probabilities=probs,
        frame_seconds=frame_sec,
        speaker_col=1,
        audio=audio,
        sample_rate=sr,
    )
    assert solo1 is not None
    assert solo1.start_sec >= 12.95
    assert solo1.end_sec <= 21.05
    assert solo1.duration_sec >= 5.0
    assert solo1.max_other_prob <= 0.10


def test_voice_extraction_auto_register_and_manual_review_flow(tmp_path: Path):
    dialogue_wav = _make_speech_like_wav(tmp_path / "talk.wav", duration_sec=24.0, sr=16000)

    def fake_diarize(audio_path: str) -> DiarizationResult:
        n_frames = 2400
        probs = np.zeros((n_frames, 8), dtype=np.float32)
        probs[100:900, 0] = 0.96   # 说话人1: 1s - 9s
        probs[1000:1200, 0] = 0.90 # overlap
        probs[1000:1200, 1] = 0.88 # overlap
        probs[1300:2200, 1] = 0.95 # 说话人2: 13s - 22s
        return DiarizationResult(
            segments=[
                SpeakerSegment(1.0, 9.0, "说话人1", 0.96),
                SpeakerSegment(13.0, 22.0, "说话人2", 0.95),
            ],
            probabilities=probs,
            frame_seconds=0.01,
            duration=24.0,
            speaker_ids=("说话人1", "说话人2", None, None, None, None, None, None),
        )

    async def fake_transcribe_dialogue(audio_path: str, diarization: DiarizationResult):
        return [
            {"speaker": "说话人1", "start": 1.0, "end": 5.0, "text": "你叫什么名字？最近在监区改造表现怎么样？"},
            {"speaker": "说话人2", "start": 13.0, "end": 18.0, "text": "报告警官，我叫李四，最近都能按时完成劳动任务，深刻反省了自己的错误。"},
        ]

    # Case A: High-confidence LLM role classification -> auto-registers inmate voice
    async def fake_llm_high(**kwargs):
        return {
            "speakers": {
                "说话人1": {"role": "officer", "confidence": 0.97, "reason": "主导提问并询问监区改造情况"},
                "说话人2": {"role": "inmate", "confidence": 0.96, "reason": "称呼对方为警官并汇报个人改造"},
            }
        }

    svc_high = VoiceService(
        db_path=str(tmp_path / "voices_a.db"),
        storage_dir=str(tmp_path / "storage_a"),
        transcribe_clip_fn=lambda p: "报告警官，我叫李四，最近表现还可以。",
        diarize_fn=fake_diarize,
        transcribe_dialogue_fn=fake_transcribe_dialogue,
        llm_complete_json_fn=fake_llm_high,
    )
    reset_voice_service_for_tests(svc_high)

    app = FastAPI()
    app.include_router(voices_router)

    try:
        with TestClient(app) as client:
            with open(dialogue_wav, "rb") as f:
                resp = client.post(
                    "/v1/voices/extract",
                    data={
                        "auto_register_role": "inmate",
                        "register_name": "在押人员-李四",
                        "metadata": '{"case_id":"C2026-001","subject_id":"S0042"}',
                    },
                    files={"file": ("talk.wav", f, "audio/wav")},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "completed"
            assert data["auto_registered_voice_id"] is not None
            voice_id = data["auto_registered_voice_id"]
            assert len(data["candidates"]) == 2
            inmate_cand = [c for c in data["candidates"] if c["role"] == "inmate"][0]
            assert inmate_cand["speaker_label"] == "说话人2"
            assert inmate_cand["confidence"] >= 0.95
            assert inmate_cand["registered_voice_id"] == voice_id

            # Verify registered voice is retrievable, playable, and deletable.
            v_resp = client.get(f"/v1/voices/{voice_id}")
            assert v_resp.status_code == 200
            v_data = v_resp.json()
            assert v_data["name"] == "在押人员-李四"
            assert v_data["role"] == "inmate"
            assert v_data["metadata"]["case_id"] == "C2026-001"
            assert v_data["metadata"]["auto_registered"] is True

            sample_resp = client.get(f"/v1/voices/{voice_id}/sample")
            assert sample_resp.status_code == 200
            assert sample_resp.content[:4] == b"RIFF"

            del_resp = client.delete(f"/v1/voices/{voice_id}")
            assert del_resp.status_code == 200
            assert client.get(f"/v1/voices/{voice_id}").status_code == 404
    finally:
        reset_voice_service_for_tests(None)

    # Case B: Low-confidence LLM classification -> needs_review -> preview -> manual confirm
    async def fake_llm_low(**kwargs):
        return {
            "speakers": {
                "说话人1": {"role": "officer", "confidence": 0.62, "reason": "语料较短"},
                "说话人2": {"role": "inmate", "confidence": 0.61, "reason": "语料较短"},
            }
        }

    svc_low = VoiceService(
        db_path=str(tmp_path / "voices_b.db"),
        storage_dir=str(tmp_path / "storage_b"),
        transcribe_clip_fn=lambda p: "嗯，我知道了。",
        diarize_fn=fake_diarize,
        transcribe_dialogue_fn=fake_transcribe_dialogue,
        llm_complete_json_fn=fake_llm_low,
    )
    reset_voice_service_for_tests(svc_low)
    try:
        with TestClient(app) as client:
            with open(dialogue_wav, "rb") as f:
                resp = client.post(
                    "/v1/voices/extract",
                    data={"auto_register_role": "inmate"},
                    files={"file": ("talk.wav", f, "audio/wav")},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "needs_review"
            assert data["auto_registered_voice_id"] is None
            extract_id = data["extract_id"]

            # Preview candidate audio before confirming
            cand_sample = client.get(
                f"/v1/voices/extract/{extract_id}/candidates/说话人2/sample"
            )
            assert cand_sample.status_code == 200
            assert cand_sample.content[:4] == b"RIFF"

            # Manual confirmation registers the chosen speaker
            confirm = client.post(
                f"/v1/voices/extract/{extract_id}/confirm",
                json={
                    "speaker_label": "说话人2",
                    "name": "人工确认-王五",
                    "role": "inmate",
                    "metadata": {"reviewed_by": "admin"},
                },
            )
            assert confirm.status_code == 200
            body = confirm.json()
            assert body["extraction"]["status"] == "confirmed"
            assert body["voice"]["name"] == "人工确认-王五"
            assert body["voice"]["metadata"]["confirmed_manually"] is True

            # Verify staging TTL cleanup removes expired entries + files
            cleaned = svc_low.cleanup_expired_staging(now=time.time() + 100 * 3600)
            assert cleaned == 1
            assert svc_low.get_extraction(extract_id) is None
    finally:
        reset_voice_service_for_tests(None)


def test_stereo_channel_mapping_extraction(tmp_path: Path):
    stereo_wav = _make_speech_like_wav(
        tmp_path / "stereo_talk.wav", duration_sec=12.0, sr=16000, channels=2
    )
    svc = VoiceService(
        db_path=str(tmp_path / "stereo.db"),
        storage_dir=str(tmp_path / "stereo_store"),
        transcribe_clip_fn=lambda p: "左声道或右声道测试文本。",
    )
    reset_voice_service_for_tests(svc)
    app = FastAPI()
    app.include_router(voices_router)
    try:
        with TestClient(app) as client:
            with open(stereo_wav, "rb") as f:
                resp = client.post(
                    "/v1/voices/extract",
                    data={
                        "channel_mapping": "left:officer,right:inmate",
                        "auto_register_role": "inmate",
                        "register_name": "双声道-罪犯B",
                    },
                    files={"file": ("stereo_talk.wav", f, "audio/wav")},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "completed"
            assert data["auto_registered_voice_id"] is not None
            assert len(data["candidates"]) == 2
            roles = {c["role"] for c in data["candidates"]}
            assert roles == {"officer", "inmate"}
    finally:
        reset_voice_service_for_tests(None)


def test_clean_reference_waveform_hum_removal_and_ffmpeg_fallback():
    from types import SimpleNamespace
    from unittest.mock import patch

    from app.services.voices.audio_clean import (
        _needs_broadband_denoise,
        _remove_hum_and_rumble,
        clean_reference_waveform,
    )

    sr = 24000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)

    # Pure continuous sine tone must NOT trigger broadband denoise (dynamic pauses absent).
    pure_tone = 0.2 * np.sin(2.0 * np.pi * 240.0 * t)
    assert _needs_broadband_denoise(pure_tone, sr) is False

    # Strong DC + 50Hz mains hum + broadband hiss + speech bursts
    rng = np.random.default_rng(42)
    hum = 0.15 + 0.12 * np.sin(2.0 * np.pi * 50.0 * t)
    hiss = rng.normal(0.0, 0.015, size=t.shape).astype(np.float32)
    speech_env = np.where((t % 0.6) < 0.35, 0.22, 0.0).astype(np.float32)
    noisy_speech = hum + hiss + speech_env * np.sin(2.0 * np.pi * 260.0 * t)
    assert _needs_broadband_denoise(_remove_hum_and_rumble(noisy_speech, sr), sr) is True

    with patch("app.services.voices.audio_clean.shutil.which", return_value=None):
        cleaned = clean_reference_waveform(noisy_speech, sample_rate=sr, denoise=True)
    assert abs(float(np.mean(cleaned))) < 0.01
    # Check 50Hz energy dropped dramatically compared to 260Hz vocal energy
    spec = np.abs(np.fft.rfft(cleaned))
    freqs = np.fft.rfftfreq(len(cleaned), d=1.0 / sr)
    p50 = float(spec[np.argmin(np.abs(freqs - 50.0))])
    p260 = float(spec[np.argmin(np.abs(freqs - 260.0))])
    assert p50 < p260 * 0.05

    # When ffmpeg is present, afftdn filter is called and valid float32 PCM is accepted
    calls: list[list[str]] = []

    def _fake_run(cmd, *, input, capture_output, check, timeout):
        calls.append(list(cmd))
        arr = np.frombuffer(input, dtype="<f4") * 0.9
        return SimpleNamespace(stdout=arr.astype("<f4").tobytes())

    with patch("app.services.voices.audio_clean.shutil.which", return_value="/usr/bin/ffmpeg"):
        with patch("app.services.voices.audio_clean.subprocess.run", side_effect=_fake_run):
            clean_reference_waveform(noisy_speech, sample_rate=sr, denoise=True)
    assert len(calls) == 1
    assert any("afftdn=" in part for part in calls[0])


def test_patch_voice_updates_prompt_text_and_cleans_audio_idempotently(tmp_path: Path):
    import asyncio
    from unittest.mock import patch

    wav = _make_speech_like_wav(tmp_path / "voice_raw.wav", duration_sec=3.0, sr=24000)
    svc = VoiceService(
        db_path=str(tmp_path / "patch.db"),
        storage_dir=str(tmp_path / "patch_store"),
        transcribe_clip_fn=lambda p: "原始自动转写。",
    )
    reset_voice_service_for_tests(svc)
    app = FastAPI()
    app.include_router(voices_router)
    try:
        #dialogue_extract registration must skip duplicate denoise while marking cleaned
        clean_flags: list[bool] = []
        orig_convert = __import__(
            "app.services.voices.service", fromlist=["_convert_to_24k_mono_wav"]
        )._convert_to_24k_mono_wav

        def _spy_convert(src, dst, *, denoise=True):
            clean_flags.append(bool(denoise))
            return orig_convert(src, dst, denoise=denoise)

        with patch("app.services.voices.service._convert_to_24k_mono_wav", side_effect=_spy_convert):
            v_ext = asyncio.run(
                svc.register_voice(
                    name="谈话提取",
                    role="inmate",
                    source_path=str(wav),
                    source_type="dialogue_extract",
                )
            )
            assert clean_flags == [False]
            assert v_ext.metadata.get("audio_cleaned") is True

            # Simulate legacy pre-existing voice without audio_cleaned flag
            v_legacy = asyncio.run(
                svc.register_voice(name="旧音色", role="officer", source_path=str(wav))
            )
            svc._store.update_voice(v_legacy.voice_id, metadata={})
            clean_flags.clear()

            with TestClient(app) as client:
                r_txt = client.patch(
                    f"/v1/voices/{v_legacy.voice_id}",
                    json={"prompt_text": "人工校对后的精准参考文本。"},
                )
                assert r_txt.status_code == 200
                assert r_txt.json()["prompt_text"] == "人工校对后的精准参考文本。"
                assert clean_flags == []

                # First clean_audio=True runs cleanup and sets audio_cleaned=True
                r_clean1 = client.patch(
                    f"/v1/voices/{v_legacy.voice_id}",
                    json={"clean_audio": True},
                )
                assert r_clean1.status_code == 200
                assert r_clean1.json()["metadata"]["audio_cleaned"] is True
                assert clean_flags == [True]

                # Second clean_audio=True is idempotent (does not double-denoise)
                r_clean2 = client.patch(
                    f"/v1/voices/{v_legacy.voice_id}",
                    json={"clean_audio": True},
                )
                assert r_clean2.status_code == 200
                assert clean_flags == [True]
    finally:
        reset_voice_service_for_tests(None)
