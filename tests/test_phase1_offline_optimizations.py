"""Phase 1 regression tests: streaming I/O, chunked splitting, fine-grained locks, language hint."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import openai_compatible
from app.core.config import settings
from app.core.exceptions import InvalidMessageException
from app.services.asr.engines import ASRFullResult, ASRSegmentResult
from app.services.asr.long_audio import prepare_long_audio
from app.utils.audio import (
    download_audio_to_temp_file,
    get_audio_duration,
    save_upload_file_to_temp_file,
)
from app.utils.audio_splitter import AudioSplitter, detect_speech_intervals_lightweight


class _FakeUploadFile:
    def __init__(self, chunks: list[bytes], filename: str = "sample.wav") -> None:
        self._chunks = list(chunks)
        self.filename = filename

    async def read(self, size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


class _FakeResponse:
    def __init__(self, chunks: list[bytes], content_length: int | None = None) -> None:
        self._chunks = chunks
        self.headers = (
            {"content-length": str(content_length)} if content_length is not None else {}
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 65536):
        yield from self._chunks


class Phase1OfflineOptimizationTests(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_upload_writes_in_chunks_and_enforces_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(settings, "TEMP_DIR", directory):
                upload = _FakeUploadFile([b"RIFF1234WAVE", b"abcd", b"efgh"])
                path, total = await save_upload_file_to_temp_file(upload, max_size=64)
                self.assertEqual(total, 20)
                self.assertEqual(Path(path).read_bytes(), b"RIFF1234WAVEabcdefgh")
                Path(path).unlink()

                oversized = _FakeUploadFile([b"a" * 10, b"b" * 10], filename="big.wav")
                with self.assertRaises(InvalidMessageException):
                    await save_upload_file_to_temp_file(oversized, max_size=15)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_streaming_url_download_writes_to_disk_and_cleans_on_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(settings, "TEMP_DIR", directory):
                with patch(
                    "app.utils.audio.requests.get",
                    return_value=_FakeResponse([b"RIFF0000WAVE", b"1234"]),
                ):
                    path = download_audio_to_temp_file(
                        "https://example.test/demo.wav", max_size=64
                    )
                    self.assertEqual(Path(path).read_bytes(), b"RIFF0000WAVE1234")
                    Path(path).unlink()

                with patch(
                    "app.utils.audio.requests.get",
                    return_value=_FakeResponse([b"12345678", b"12345678"]),
                ):
                    with self.assertRaises(InvalidMessageException):
                        download_audio_to_temp_file(
                            "https://example.test/big.wav", max_size=10
                        )
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_get_audio_duration_uses_soundfile_header_without_librosa(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "tone.wav"
            samples = np.zeros(16000 * 3, dtype=np.float32)
            sf.write(str(wav_path), samples, 16000)

            with patch(
                "app.utils.audio.librosa.load",
                side_effect=AssertionError("librosa.load should not be called"),
            ):
                duration = get_audio_duration(str(wav_path))
            self.assertAlmostEqual(duration, 3.0, places=3)

    def test_audio_splitter_uses_soundfile_streaming_without_librosa(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "long.wav"
            out_dir = Path(directory) / "out"
            out_dir.mkdir()
            samples = np.linspace(-0.2, 0.2, 16000 * 5, dtype=np.float32)
            sf.write(str(wav_path), samples, 16000)

            with (
                patch.object(settings, "MAX_SEGMENT_SEC", 2.0),
                patch(
                    "app.utils.audio_splitter.librosa.load",
                    side_effect=AssertionError("librosa.load should not be called"),
                ),
            ):
                segments = AudioSplitter().split_audio_file(
                    str(wav_path),
                    output_dir=str(out_dir),
                    speech_segments=[(0, 2000), (2000, 5000)],
                )

            self.assertGreaterEqual(len(segments), 3)
            self.assertTrue(all(seg.audio_data is None for seg in segments))
            self.assertTrue(all(Path(seg.temp_file).is_file() for seg in segments))

    def test_vad_segmenter_skips_nemotron_when_diarization_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "speech.wav"
            sr = 16000
            silence = np.zeros(sr, dtype=np.float32)
            tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
            sf.write(str(wav_path), np.concatenate([silence, tone, silence]), sr)

            intervals = detect_speech_intervals_lightweight(str(wav_path))
            self.assertEqual(len(intervals), 1)
            self.assertGreaterEqual(intervals[0][0], 800)
            self.assertLessEqual(intervals[0][1], 2300)

            with (
                patch.object(settings, "TEMP_DIR", directory),
                patch.object(settings, "OFFLINE_NO_DIARIZATION_SEGMENTER", "vad"),
                patch(
                    "app.utils.speaker_diarizer.get_speaker_diarizer",
                    side_effect=AssertionError("Nemotron should be skipped"),
                ),
            ):
                with prepare_long_audio(
                    str(wav_path),
                    enable_speaker_diarization=False,
                    model_id="confucius4-r2t2",
                ) as prepared:
                    self.assertIsNone(prepared.diarization)
                    self.assertGreaterEqual(len(prepared.segments), 1)

    def test_language_parameter_reaches_r2t2_context(self) -> None:
        app = FastAPI()
        app.include_router(openai_compatible.router)
        client = TestClient(app)
        result = ASRFullResult("你好", [ASRSegmentResult("你好", 0.0, 1.0)], 1.0)

        async def start_transcription(**kwargs):
            async def run():
                return result

            return asyncio.create_task(run())

        service = SimpleNamespace(
            start_transcription=AsyncMock(side_effect=start_transcription)
        )
        with patch(
            "app.api.v1.openai_compatible.get_offline_transcription_service",
            return_value=service,
        ):
            response = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("test.wav", b"fake", "audio/wav")},
                data={
                    "language": "zh",
                    "prompt": "技术评审会",
                    "hotwords": "AsrServe",
                    "response_format": "json",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        options = service.start_transcription.call_args.kwargs["options"]
        self.assertEqual(options.hotwords, "Languages: zh\n技术评审会\nAsrServe")

    def test_uniform_speaker_boundary_snapping_fixes_mid_word_cuts(self) -> None:
        from app.services.asr.speaker_attribution import (
            snap_speaker_boundaries_to_punctuation,
        )

        turns = [
            ASRSegmentResult("大家好，今天我们来评审一下语音识别底座方", 0.0, 8.0, "说话人1"),
            ASRSegmentResult("案。好的，目前我们部署了说话人分离，实", 8.0, 20.6, "说话人2"),
            ASRSegmentResult("测下来效果怎么样？包括并发延迟，非", 20.6, 30.2, "说话人1"),
            ASRSegmentResult("常稳定。延迟在200ms以内。", 30.2, 45.2, "说话人2"),
        ]
        snapped = snap_speaker_boundaries_to_punctuation(turns)
        self.assertEqual(
            [t.text for t in snapped],
            [
                "大家好，今天我们来评审一下语音识别底座方案。",
                "好的，目前我们部署了说话人分离，",
                "实测下来效果怎么样？包括并发延迟，",
                "非常稳定。延迟在200ms以内。",
            ],
        )
        # Lossless invariant: full concatenated text is identical
        self.assertEqual(
            "".join(t.text for t in snapped), "".join(t.text for t in turns)
        )

        # English sentence boundary snap + decimal point protection
        en_turns = [
            ASRSegmentResult("I know you are all over the ", 0.0, 6.7, "说话人1"),
            ASRSegmentResult("place. Well, version 3.14 works.", 6.7, 12.0, "说话人2"),
        ]
        en_snapped = snap_speaker_boundaries_to_punctuation(en_turns)
        self.assertEqual(en_snapped[0].text, "I know you are all over the place. ")
        self.assertEqual(en_snapped[1].text, "Well, version 3.14 works.")


if __name__ == "__main__":
    unittest.main()
