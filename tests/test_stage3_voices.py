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
