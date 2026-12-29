"""High-level Voice Library service: CRUD, TTS resolution, and dialogue extraction."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Optional

import librosa
import soundfile as sf

from app.core.config import settings
from app.core.exceptions import InvalidParameterException, NotFoundException
from app.core.executor import run_sync
from app.core.metrics import get_metrics
from app.services.asr.long_audio import PreparedLongAudio
from app.services.asr.runtime import get_runtime_router
from app.services.audio import get_audio_service
from app.utils.audio import cleanup_temp_file, save_upload_file_to_temp_file
from app.utils.audio_splitter import AudioSplitter
from app.utils.speaker_diarizer import DiarizationResult, get_speaker_diarizer

from .extractor import (
    VALID_ROLES,
    crop_audio_clip,
    find_best_channel_slice,
    find_best_solo_interval,
    identify_dialogue_roles,
    parse_channel_mapping,
    sanitize_filename_token,
)
from .audio_clean import write_clean_prompt_wav_24k
from .store import SQLiteVoiceStore, VoiceExtractionRecord, VoiceRecord

logger = logging.getLogger(__name__)


def _default_transcribe_clip(wav_path: str, language: str = "zh") -> str:
    """Transcribe a short 3-10s reference clip via local R2T2 + punctuation."""
    from app.services.asr.punctuation import restore_punctuation
    from app.services.realtime.client import transcribe_segment

    audio, _ = librosa.load(wav_path, sr=16000, mono=True)
    context = f"Languages: {language.strip()}" if language and language.strip() != "auto" else ""
    raw = transcribe_segment(audio, context)
    if not raw:
        return ""
    punctuated = restore_punctuation([raw])
    return (punctuated[0] if punctuated else raw).strip()


def _convert_to_24k_mono_wav(
    src_path: str, dst_path: str, *, denoise: bool = True
) -> float:
    try:
        return write_clean_prompt_wav_24k(src_path, dst_path, denoise=denoise)
    except ValueError as exc:
        raise InvalidParameterException("Uploaded reference audio is empty") from exc


def _run_segments_with_existing_diarization(
    engine: Any,
    normalized_path: str,
    diarization: DiarizationResult,
    hotwords: str = "Languages: zh",
) -> list[dict[str, Any]]:
    """Transcribe a normalized mono recording reusing an existing Nemotron diarization pass."""
    Path(settings.TEMP_DIR).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="voice-asr-", dir=settings.TEMP_DIR
    ) as tmp_dir:
        segments = AudioSplitter().split_audio_file(
            normalized_path,
            output_dir=tmp_dir,
            speech_segments=diarization.speech_intervals_ms(),
        )
        seg_results = engine.transcribe_segments(
            segments,
            hotwords=hotwords,
            sample_rate=16000,
            word_timestamps=True,
        )
        asr_result = PreparedLongAudio(
            segments=segments,
            duration=diarization.duration,
            diarization=diarization,
        ).finish(
            seg_results,
            1.0,
            word_timestamps=False,
            snap_boundaries=(getattr(engine, "aligner", None) is None),
        )
        return [
            {
                "speaker": seg.speaker_id or "未知说话人",
                "start": round(seg.start_time, 3),
                "end": round(seg.end_time, 3),
                "text": seg.text,
            }
            for seg in asr_result.segments
            if seg.text
        ]


class VoiceService:
    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        storage_dir: Optional[str] = None,
        transcribe_clip_fn: Optional[Callable[[str], str]] = None,
        diarize_fn: Optional[Callable[[str], DiarizationResult]] = None,
        transcribe_dialogue_fn: Optional[Callable[..., Any]] = None,
        llm_complete_json_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._db_path = db_path or settings.VOICE_DB_PATH
        self._storage_dir = Path(storage_dir or settings.VOICE_STORAGE_DIR)
        self._registered_dir = self._storage_dir / "registered"
        self._staging_dir = self._storage_dir / "staging"
        self._registered_dir.mkdir(parents=True, exist_ok=True)
        self._staging_dir.mkdir(parents=True, exist_ok=True)

        self._store = SQLiteVoiceStore(self._db_path)
        self._transcribe_clip_fn = transcribe_clip_fn or _default_transcribe_clip
        self._diarize_fn = diarize_fn
        self._transcribe_dialogue_fn = transcribe_dialogue_fn
        self._llm_complete_json_fn = llm_complete_json_fn

    def close(self) -> None:
        self._store.close()

    def count_voices(self) -> int:
        return self._store.count_voices()

    def get_voice(self, voice_id: str) -> Optional[VoiceRecord]:
        return self._store.get_voice(voice_id)

    def list_voices(
        self,
        *,
        role: Optional[str] = None,
        tenant: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VoiceRecord]:
        return self._store.list_voices(
            role=role, tenant=tenant, limit=limit, offset=offset
        )

    def resolve_voice(self, voice_id: Optional[str]) -> tuple[str, str, str]:
        """Resolve a voice_id (or TTS_DEFAULT_VOICE) to (voice_id, wav_path, prompt_text)."""
        target = (voice_id or "").strip() or settings.TTS_DEFAULT_VOICE.strip()
        if not target:
            raise InvalidParameterException(
                "No voice specified and TTS_DEFAULT_VOICE is not configured. "
                "Register a voice via POST /v1/voices or use POST /v1/tts/clone."
            )

        record = self._store.get_voice(target)
        if record is not None:
            if not os.path.isfile(record.sample_path):
                raise NotFoundException(
                    f"Voice audio sample file missing for voice_id={target}"
                )
            return record.voice_id, record.sample_path, record.prompt_text

        # Allow server-configured TTS_DEFAULT_VOICE to point directly to a local WAV file.
        if (not voice_id or not voice_id.strip()) and os.path.isfile(target):
            return "default", target, ""

        raise NotFoundException(f"Voice not found: {target}")

    async def register_voice(
        self,
        *,
        name: str,
        role: str = "custom",
        language: str = "zh",
        prompt_text: Optional[str] = None,
        audio_file: Any = None,
        source_path: Optional[str] = None,
        tenant: str = "default",
        source_type: str = "upload",
        metadata: Optional[dict[str, Any]] = None,
    ) -> VoiceRecord:
        clean_role = (role or "custom").strip().lower()
        if clean_role not in VALID_ROLES:
            raise InvalidParameterException(
                f"Invalid voice role: {role} (expected one of {sorted(VALID_ROLES)})"
            )
        clean_name = (name or "").strip()
        if not clean_name:
            raise InvalidParameterException("Voice name is required")

        voice_id = f"voice_{uuid.uuid4().hex[:12]}"
        dest_path = str(self._registered_dir / f"{voice_id}.wav")
        temp_upload: Optional[str] = None
        try:
            if audio_file is not None:
                temp_upload, _ = await save_upload_file_to_temp_file(audio_file)
                in_path = temp_upload
            elif source_path and os.path.isfile(source_path):
                in_path = source_path
            else:
                raise InvalidParameterException(
                    "Audio file is required to register a voice"
                )

            duration_sec = await run_sync(
                _convert_to_24k_mono_wav,
                in_path,
                dest_path,
                denoise=(source_type != "dialogue_extract"),
            )
            resolved_prompt = (prompt_text or "").strip()
            if not resolved_prompt:
                try:
                    resolved_prompt = await run_sync(self._transcribe_clip_fn, dest_path)
                except Exception as exc:
                    logger.warning(
                        "Auto prompt_text transcription failed for %s: %s",
                        voice_id,
                        exc,
                    )
                    resolved_prompt = ""

            reg_metadata = dict(metadata or {})
            reg_metadata["audio_cleaned"] = True
            return self._store.create_voice(
                voice_id=voice_id,
                name=clean_name,
                role=clean_role,
                tenant=tenant or "default",
                language=(language or "zh").strip() or "zh",
                prompt_text=resolved_prompt,
                sample_path=dest_path,
                duration_sec=duration_sec,
                source_type=source_type,
                metadata=reg_metadata,
            )
        except Exception:
            cleanup_temp_file(dest_path)
            raise
        finally:
            if temp_upload:
                cleanup_temp_file(temp_upload)

    async def update_voice(
        self,
        voice_id: str,
        *,
        name: Optional[str] = None,
        role: Optional[str] = None,
        prompt_text: Optional[str] = None,
        clean_audio: bool = False,
    ) -> VoiceRecord:
        """Update editable voice metadata/prompt_text and optionally purify stored WAV once."""
        existing = self._store.get_voice(voice_id)
        if existing is None:
            raise NotFoundException(f"Voice not found: {voice_id}")

        clean_name: Optional[str] = None
        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                raise InvalidParameterException("Voice name cannot be empty")

        clean_role: Optional[str] = None
        if role is not None:
            clean_role = role.strip().lower()
            if clean_role not in VALID_ROLES:
                raise InvalidParameterException(
                    f"Invalid voice role: {role} (expected one of {sorted(VALID_ROLES)})"
                )

        merged_meta = dict(existing.metadata or {})
        new_duration: Optional[float] = None
        meta_to_save: Optional[dict[str, Any]] = None

        if clean_audio and not merged_meta.get("audio_cleaned"):
            if not os.path.isfile(existing.sample_path):
                raise NotFoundException(
                    f"Voice audio sample file missing for voice_id={voice_id}"
                )
            tmp_wav_path = str(
                self._registered_dir / f".{voice_id}.{uuid.uuid4().hex[:6]}.clean.wav"
            )
            try:
                new_duration = await run_sync(
                    _convert_to_24k_mono_wav,
                    existing.sample_path,
                    tmp_wav_path,
                    denoise=True,
                )
                os.replace(tmp_wav_path, existing.sample_path)
            except Exception:
                cleanup_temp_file(tmp_wav_path)
                raise
            merged_meta["audio_cleaned"] = True
            meta_to_save = merged_meta

        clean_prompt = prompt_text.strip() if prompt_text is not None else None
        updated = self._store.update_voice(
            voice_id,
            name=clean_name,
            role=clean_role,
            prompt_text=clean_prompt,
            duration_sec=new_duration,
            metadata=meta_to_save,
        )
        if updated is None:
            raise NotFoundException(f"Voice not found: {voice_id}")
        return updated

    def delete_voice(self, voice_id: str) -> Optional[VoiceRecord]:
        record = self._store.delete_voice(voice_id)
        if record is not None:
            cleanup_temp_file(record.sample_path)
        return record

    def get_extraction(self, extract_id: str) -> Optional[VoiceExtractionRecord]:
        return self._store.get_extraction(extract_id)

    def get_candidate_sample_path(
        self, extract_id: str, speaker_label: str
    ) -> Optional[str]:
        record = self._store.get_extraction(extract_id)
        if record is None:
            return None
        for cand in record.candidates:
            if cand.get("speaker_label") == speaker_label:
                path = cand.get("sample_path")
                if path and os.path.isfile(path):
                    return path
        return None

    async def _transcribe_with_existing_diarization(
        self, normalized_path: str, diarization: DiarizationResult
    ) -> list[dict[str, Any]]:
        if self._transcribe_dialogue_fn is not None:
            return await self._transcribe_dialogue_fn(normalized_path, diarization)
        async with await get_runtime_router().acquire_engine() as engine:
            return await run_sync(
                _run_segments_with_existing_diarization,
                engine,
                normalized_path,
                diarization,
            )

    async def _extract_stereo_candidates(
        self,
        source_path: str,
        ch_map: dict[int, str],
        staging_dir: Path,
    ) -> Optional[tuple[float, list[dict[str, Any]]]]:
        try:
            info = sf.info(source_path)
            if info.channels < 2:
                return None
            audio_duration_sec = float(info.frames) / float(info.samplerate)
            raw_data, raw_sr = await run_sync(
                lambda: sf.read(source_path, always_2d=True, dtype="float32")
            )
            candidates: list[dict[str, Any]] = []
            for ch_idx, role_name in sorted(ch_map.items()):
                if ch_idx >= raw_data.shape[1]:
                    continue
                speaker_label = f"声道{ch_idx + 1}"
                clip_cand = await run_sync(
                    find_best_channel_slice, raw_data[:, ch_idx], raw_sr
                )
                if clip_cand is None:
                    continue
                clip_path = str(
                    staging_dir / f"{sanitize_filename_token(speaker_label)}.wav"
                )
                clip_dur = await run_sync(
                    crop_audio_clip,
                    source_path,
                    start_sec=clip_cand.start_sec,
                    end_sec=clip_cand.end_sec,
                    dest_path=clip_path,
                    target_sr=24000,
                    channel=ch_idx,
                )
                prompt_text = ""
                try:
                    prompt_text = await run_sync(self._transcribe_clip_fn, clip_path)
                except Exception as exc:
                    logger.warning(
                        "Clip transcription failed for %s: %s", speaker_label, exc
                    )
                candidates.append(
                    {
                        "speaker_label": speaker_label,
                        "role": role_name,
                        "confidence": 1.0,
                        "reason": f"双声道分离映射 (channel={ch_idx})",
                        "sample_path": clip_path,
                        "start_sec": clip_cand.start_sec,
                        "end_sec": clip_cand.end_sec,
                        "duration_sec": clip_dur,
                        "score": clip_cand.score,
                        "snr_db": clip_cand.snr_score,
                        "prompt_text": prompt_text,
                        "registered_voice_id": None,
                    }
                )
            return audio_duration_sec, candidates
        except Exception as exc:
            logger.warning(
                "Stereo channel mapping skipped (%s); falling back to mono diarization",
                exc,
            )
            return None

    async def _extract_mono_candidates(
        self,
        *,
        normalized_path: str,
        original_path: str,
        staging_dir: Path,
        context_hint: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Single-pass Nemotron diarization + ASR dialogue turns + solo clip extraction + LLM role ID."""
        diarize_fn = self._diarize_fn or get_speaker_diarizer().diarize
        diarization: DiarizationResult = await run_sync(diarize_fn, normalized_path)
        dialogue_turns = await self._transcribe_with_existing_diarization(
            normalized_path, diarization
        )
        dialogue_preview = list(dialogue_turns[:25])

        mono_16k, _ = await run_sync(
            lambda: librosa.load(normalized_path, sr=16000, mono=True)
        )
        speaker_cols: list[tuple[int, str]] = [
            (col, label)
            for col, label in enumerate(diarization.speaker_ids)
            if label is not None
        ]
        speaker_labels = [label for _, label in speaker_cols]

        role_map = await identify_dialogue_roles(
            dialogue_turns,
            speaker_labels,
            context_hint=context_hint,
            llm_complete_json=self._llm_complete_json_fn,
        )

        crop_source = original_path if os.path.isfile(original_path) else normalized_path
        candidates: list[dict[str, Any]] = []
        for col, speaker_label in speaker_cols:
            solo = await run_sync(
                find_best_solo_interval,
                probabilities=diarization.probabilities,
                frame_seconds=diarization.frame_seconds,
                speaker_col=col,
                audio=mono_16k,
                sample_rate=16000,
            )
            role_info = role_map.get(speaker_label)
            clip_path: Optional[str] = None
            clip_dur = 0.0
            prompt_text = ""
            if solo is not None:
                clip_path = str(
                    staging_dir / f"{sanitize_filename_token(speaker_label)}.wav"
                )
                clip_dur = await run_sync(
                    crop_audio_clip,
                    crop_source,
                    start_sec=solo.start_sec,
                    end_sec=solo.end_sec,
                    dest_path=clip_path,
                    target_sr=24000,
                )
                try:
                    prompt_text = await run_sync(self._transcribe_clip_fn, clip_path)
                except Exception as exc:
                    logger.warning(
                        "Clip transcription failed for %s: %s", speaker_label, exc
                    )

            candidates.append(
                {
                    "speaker_label": speaker_label,
                    "role": role_info.role if role_info else "unknown",
                    "confidence": role_info.confidence if role_info else 0.0,
                    "reason": role_info.reason if role_info else "",
                    "sample_path": clip_path,
                    "start_sec": solo.start_sec if solo else None,
                    "end_sec": solo.end_sec if solo else None,
                    "duration_sec": clip_dur,
                    "score": solo.score if solo else 0.0,
                    "snr_db": solo.snr_score if solo else 0.0,
                    "prompt_text": prompt_text,
                    "registered_voice_id": None,
                }
            )
        return candidates, dialogue_preview

    async def _try_auto_register(
        self,
        *,
        extract_id: str,
        target_role: Optional[str],
        register_name: Optional[str],
        candidates: list[dict[str, Any]],
        tenant: str,
        metadata: Optional[dict[str, Any]],
    ) -> tuple[str, Optional[str]]:
        if target_role is None:
            return "needs_review", None
        threshold = settings.VOICE_EXTRACT_AUTO_REGISTER_THRESHOLD
        matched = [
            c
            for c in candidates
            if c["role"] == target_role
            and c.get("sample_path")
            and os.path.isfile(c["sample_path"])
        ]
        if len(matched) != 1 or float(matched[0]["confidence"]) < threshold:
            return "needs_review", None

        chosen = matched[0]
        voice_name = (register_name or "").strip() or f"{target_role}_{extract_id[-6:]}"
        reg_meta = dict(metadata or {})
        reg_meta.update(
            {
                "extract_id": extract_id,
                "speaker_label": chosen["speaker_label"],
                "role_confidence": chosen["confidence"],
                "role_reason": chosen["reason"],
                "auto_registered": True,
            }
        )
        voice = await self.register_voice(
            name=voice_name,
            role=target_role,
            language="zh",
            prompt_text=chosen.get("prompt_text") or "",
            source_path=chosen["sample_path"],
            tenant=tenant,
            source_type="dialogue_extract",
            metadata=reg_meta,
        )
        chosen["registered_voice_id"] = voice.voice_id
        return "completed", voice.voice_id

    async def extract_from_dialogue(
        self,
        *,
        audio_file: Any = None,
        audio_address: Optional[str] = None,
        uploaded_path: Optional[str] = None,
        filename: Optional[str] = None,
        auto_register_role: Optional[str] = None,
        register_name: Optional[str] = None,
        channel_mapping: Optional[str] = None,
        context_hint: str = "",
        tenant: str = "default",
        metadata: Optional[dict[str, Any]] = None,
    ) -> VoiceExtractionRecord:
        extract_id = f"ext_{uuid.uuid4().hex[:12]}"
        staging_dir = self._staging_dir / extract_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        target_role = (auto_register_role or "").strip().lower() or None
        if target_role is not None and target_role not in {"officer", "inmate"}:
            raise InvalidParameterException(
                "auto_register_role must be 'officer' or 'inmate'"
            )

        resources = ExitStack()
        staged_upload: Optional[str] = uploaded_path
        try:
            if audio_file is not None and staged_upload is None:
                staged_upload, _ = await save_upload_file_to_temp_file(audio_file)
                if not filename:
                    filename = getattr(audio_file, "filename", None)

            ch_map = parse_channel_mapping(channel_mapping)
            candidates: list[dict[str, Any]] = []
            dialogue_preview: list[dict[str, Any]] = []
            audio_duration_sec = 0.0

            stereo_result = (
                await self._extract_stereo_candidates(staged_upload, ch_map, staging_dir)
                if ch_map and staged_upload and os.path.isfile(staged_upload)
                else None
            )
            if stereo_result is not None:
                audio_duration_sec, candidates = stereo_result
            else:
                audio_prep = await run_sync(
                    resources.enter_context,
                    get_audio_service().prepare(
                        audio_address=audio_address,
                        uploaded_path=staged_upload,
                        filename=filename,
                        task_id=extract_id,
                        sample_rate=16000,
                    ),
                )
                staged_upload = None
                audio_duration_sec = audio_prep.duration
                candidates, dialogue_preview = await self._extract_mono_candidates(
                    normalized_path=audio_prep.normalized_path,
                    original_path=audio_prep.original_path,
                    staging_dir=staging_dir,
                    context_hint=context_hint,
                )

            status, auto_voice_id = await self._try_auto_register(
                extract_id=extract_id,
                target_role=target_role,
                register_name=register_name,
                candidates=candidates,
                tenant=tenant,
                metadata=metadata,
            )

            record = self._store.create_extraction(
                extract_id=extract_id,
                tenant=tenant or "default",
                status=status,
                audio_duration_sec=audio_duration_sec,
                target_role=target_role,
                candidates=candidates,
                dialogue_preview=dialogue_preview,
                auto_registered_voice_id=auto_voice_id,
                metadata=metadata or {},
                ttl_hours=settings.VOICE_EXTRACT_STAGING_TTL_HOURS,
            )
            get_metrics().inc_voice_extract()
            return record
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            get_metrics().inc_voice_extract()
            raise
        finally:
            if staged_upload:
                cleanup_temp_file(staged_upload)
            resources.close()

    async def confirm_extraction(
        self,
        extract_id: str,
        *,
        speaker_label: str,
        name: str,
        role: str = "inmate",
        language: str = "zh",
        prompt_text: Optional[str] = None,
        tenant: str = "default",
        metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[VoiceRecord, VoiceExtractionRecord]:
        extraction = self._store.get_extraction(extract_id)
        if extraction is None:
            raise NotFoundException(f"Extraction not found: {extract_id}")

        chosen = None
        for cand in extraction.candidates:
            if cand.get("speaker_label") == speaker_label:
                chosen = cand
                break
        if chosen is None:
            raise NotFoundException(
                f"Speaker '{speaker_label}' not found in extraction {extract_id}"
            )
        sample_path = chosen.get("sample_path")
        if not sample_path or not os.path.isfile(sample_path):
            raise NotFoundException(
                f"Staging audio sample expired or missing for '{speaker_label}'"
            )

        reg_meta = dict(extraction.metadata or {})
        reg_meta.update(metadata or {})
        reg_meta.update(
            {
                "extract_id": extract_id,
                "speaker_label": speaker_label,
                "role_confidence": chosen.get("confidence", 0.0),
                "role_reason": chosen.get("reason", ""),
                "confirmed_manually": True,
            }
        )
        resolved_prompt = (
            prompt_text.strip()
            if prompt_text is not None and prompt_text.strip()
            else (chosen.get("prompt_text") or "")
        )
        voice = await self.register_voice(
            name=name,
            role=role,
            language=language,
            prompt_text=resolved_prompt,
            source_path=sample_path,
            tenant=tenant or extraction.tenant,
            source_type="dialogue_extract",
            metadata=reg_meta,
        )
        chosen["registered_voice_id"] = voice.voice_id
        updated = self._store.update_extraction(
            extract_id,
            status="confirmed",
            candidates=extraction.candidates,
            auto_registered_voice_id=voice.voice_id,
        )
        assert updated is not None
        return voice, updated

    def cleanup_expired_staging(self, *, now: Optional[float] = None) -> int:
        deleted, expired_ids = self._store.cleanup_expired_extractions(now=now)
        for ext_id in expired_ids:
            shutil.rmtree(self._staging_dir / ext_id, ignore_errors=True)
        if deleted > 0:
            logger.info(
                "Cleaned up %d expired voice extraction staging entries", deleted
            )
        return deleted


_voice_service: Optional[VoiceService] = None


def get_voice_service() -> VoiceService:
    global _voice_service
    if _voice_service is None:
        _voice_service = VoiceService()
    return _voice_service


def reset_voice_service_for_tests(service: Optional[VoiceService] = None) -> None:
    global _voice_service
    if _voice_service is not None and _voice_service is not service:
        try:
            _voice_service.close()
        except Exception:
            pass
    _voice_service = service
