"""Background async job queue, progress tracking, webhook delivery, and cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

import requests

from app.api.v1.openai_compatible import ResponseFormat, build_transcription_payload
from app.core.config import settings
from app.core.executor import run_sync
from app.services.asr.offline_transcription_service import (
    OfflineTranscriptionOptions,
    get_offline_transcription_service,
)
from app.utils.audio import cleanup_temp_file, save_upload_file_to_temp_file

from .store import JobRecord, SQLiteJobStore

logger = logging.getLogger(__name__)


def _stage_to_progress(stage: str, completed: int, total: int) -> int:
    ratio = (completed / total) if total > 0 else 1.0
    ratio = max(0.0, min(1.0, ratio))
    if stage == "preparing":
        return 5 + int(15 * ratio)
    if stage == "recognizing":
        return 20 + int(55 * ratio)
    if stage == "punctuating":
        return 75 + int(10 * ratio)
    if stage == "aligning":
        return 85 + int(13 * ratio)
    return 98


class AsyncJobManager:
    """Manages SQLite-backed offline ASR jobs with worker pool and periodic sweeper."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        storage_dir: Optional[str] = None,
        max_workers: Optional[int] = None,
        retention_hours: Optional[float] = None,
        max_completed_records: Optional[int] = None,
        cleanup_interval_seconds: Optional[int] = None,
    ) -> None:
        self.db_path = db_path or settings.JOB_DB_PATH
        self.storage_dir = Path(storage_dir or settings.JOB_STORAGE_DIR)
        self.inputs_dir = self.storage_dir / "inputs"
        self.results_dir = self.storage_dir / "results"
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.max_workers = max(1, max_workers or settings.JOB_MAX_WORKERS)
        self.retention_hours = (
            retention_hours
            if retention_hours is not None
            else settings.JOB_RETENTION_HOURS
        )
        self.max_completed_records = (
            max_completed_records
            if max_completed_records is not None
            else settings.JOB_MAX_COMPLETED_RECORDS
        )
        self.cleanup_interval_seconds = (
            cleanup_interval_seconds
            if cleanup_interval_seconds is not None
            else settings.JOB_CLEANUP_INTERVAL_SECONDS
        )

        self.store = SQLiteJobStore(self.db_path)
        self._wakeup = asyncio.Event()
        self._workers: list[asyncio.Task[None]] = []
        self._webhook_queue: asyncio.Queue[tuple[JobRecord, Any]] = asyncio.Queue(
            maxsize=1000
        )
        self._webhook_workers: list[asyncio.Task[None]] = []
        self._cleanup_task: Optional[asyncio.Task[None]] = None
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._wakeup = asyncio.Event()
        self._webhook_queue = asyncio.Queue(maxsize=1000)
        interrupted = self.store.recover_interrupted_jobs()
        for record in interrupted:
            if record.input_path:
                cleanup_temp_file(record.input_path)
        if interrupted:
            logger.warning(
                "Recovered %d interrupted ASR jobs from previous run", len(interrupted)
            )
        self.run_cleanup_once()
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"asr-job-worker-{idx}")
            for idx in range(self.max_workers)
        ]
        self._webhook_workers = [
            asyncio.create_task(
                self._webhook_loop(idx), name=f"asr-webhook-worker-{idx}"
            )
            for idx in range(2)
        ]
        self._cleanup_task = asyncio.create_task(
            self._cleanup_loop(), name="asr-job-cleanup"
        )
        # Wake workers in case queued jobs survived restart.
        self._wakeup.set()
        logger.info(
            "AsyncJobManager started: workers=%d, webhook_workers=%d, retention_hours=%.1f, max_completed=%d",
            self.max_workers,
            len(self._webhook_workers),
            self.retention_hours,
            self.max_completed_records,
        )

    async def stop(self) -> None:
        if self._running:
            self._running = False
            for task in list(self._active_tasks.values()):
                task.cancel()
            tasks = [*self._workers, *self._webhook_workers]
            if self._cleanup_task is not None:
                tasks.append(self._cleanup_task)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._workers.clear()
            self._webhook_workers.clear()
            self._cleanup_task = None
            self._active_tasks.clear()
            logger.info("AsyncJobManager stopped")
        self.store.close()

    async def submit_job(
        self,
        *,
        audio_file: Any = None,
        audio_address: Optional[str] = None,
        filename: Optional[str] = None,
        hotwords: str = "",
        enable_speaker_diarization: bool = True,
        word_timestamps: bool = False,
        response_format: ResponseFormat = ResponseFormat.VERBOSE_JSON,
        language: Optional[str] = None,
        webhook_url: Optional[str] = None,
        pipeline: Optional[dict[str, Any]] = None,
        tts_prompt_audio: Any = None,
    ) -> JobRecord:
        job_id = f"job-{uuid.uuid4().hex[:16]}"
        staged_path: Optional[str] = None
        staged_prompt_path: Optional[str] = None
        if audio_file is not None:
            temp_path, _ = await save_upload_file_to_temp_file(
                audio_file, target_dir=str(self.inputs_dir)
            )
            suffix = Path(temp_path).suffix or ".wav"
            target = self.inputs_dir / f"{job_id}{suffix}"
            os.replace(temp_path, target)
            staged_path = str(target)
            if not filename:
                filename = getattr(audio_file, "filename", None)

        if tts_prompt_audio is not None:
            try:
                p_temp, _ = await save_upload_file_to_temp_file(
                    tts_prompt_audio, target_dir=str(self.inputs_dir)
                )
                p_suffix = Path(p_temp).suffix or ".wav"
                p_target = self.inputs_dir / f"{job_id}_prompt{p_suffix}"
                os.replace(p_temp, p_target)
                staged_prompt_path = str(p_target)
            except BaseException:
                if staged_path:
                    cleanup_temp_file(staged_path)
                raise

        job_options: dict[str, Any] = {
            "hotwords": hotwords,
            "enable_speaker_diarization": enable_speaker_diarization,
            "word_timestamps": word_timestamps,
        }
        if pipeline is not None:
            pipeline_cfg = dict(pipeline)
            if staged_prompt_path:
                pipeline_cfg["tts_prompt_wav_path"] = staged_prompt_path
            job_options["pipeline"] = pipeline_cfg

        try:
            record = self.store.create_job(
                job_id=job_id,
                filename=filename,
                audio_address=None if staged_path else audio_address,
                input_path=staged_path,
                options=job_options,
                response_format=response_format.value,
                language=language,
                webhook_url=webhook_url,
            )
        except BaseException:
            if staged_path:
                cleanup_temp_file(staged_path)
            if staged_prompt_path:
                cleanup_temp_file(staged_prompt_path)
            raise

        self._wakeup.set()
        return record

    def get_job_audio_path(self, job_id: str) -> Optional[tuple[str, str]]:
        """Locate synthesized TTS audio file for a completed pipeline job."""
        for ext, media_type in (
            ("wav", "audio/wav"),
            ("mp3", "audio/mpeg"),
            ("pcm", "audio/pcm"),
        ):
            candidate = self.results_dir / f"{job_id}.tts.{ext}"
            if candidate.is_file():
                return str(candidate), media_type
        return None

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        return self.store.get_job(job_id)

    def list_jobs(
        self, *, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> list[JobRecord]:
        return self.store.list_jobs(status=status, limit=limit, offset=offset)

    def load_result(self, record: JobRecord) -> Any:
        if not record.result_path or not os.path.isfile(record.result_path):
            return None
        with open(record.result_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    async def cancel_or_delete_job(self, job_id: str) -> Optional[dict[str, Any]]:
        record = self.store.get_job(job_id)
        if record is None:
            return None

        if record.status in ("queued", "processing"):
            input_path = record.input_path
            pipeline_cfg = record.options.get("pipeline")
            prompt_path = (
                str(pipeline_cfg.get("tts_prompt_wav_path"))
                if isinstance(pipeline_cfg, dict) and pipeline_cfg.get("tts_prompt_wav_path")
                else None
            )
            updated = self.store.mark_cancelled(job_id)
            running_task = self._active_tasks.get(job_id)
            if running_task is not None and not running_task.done():
                running_task.cancel()
            if running_task is None:
                if input_path:
                    cleanup_temp_file(input_path)
                if prompt_path:
                    cleanup_temp_file(prompt_path)
            return {
                "job_id": job_id,
                "action": "cancelled",
                "status": updated.status if updated else "cancelled",
            }

        deleted = self.store.delete_job(job_id)
        if deleted is not None:
            if deleted.input_path:
                cleanup_temp_file(deleted.input_path)
            if deleted.result_path:
                cleanup_temp_file(deleted.result_path)
            audio_info = self.get_job_audio_path(job_id)
            if audio_info is not None:
                cleanup_temp_file(audio_info[0])
            pipeline_cfg = deleted.options.get("pipeline")
            if isinstance(pipeline_cfg, dict) and pipeline_cfg.get("tts_prompt_wav_path"):
                cleanup_temp_file(str(pipeline_cfg["tts_prompt_wav_path"]))
        return {"job_id": job_id, "action": "deleted", "status": "deleted"}

    def run_cleanup_once(self, *, now: Optional[float] = None) -> dict[str, int]:
        current = now if now is not None else time.time()
        deleted_jobs, paths = self.store.cleanup_expired_jobs(
            retention_hours=self.retention_hours,
            max_completed_records=self.max_completed_records,
            now=current,
        )
        deleted_files = 0
        for path in paths:
            if path and os.path.exists(path):
                cleanup_temp_file(path)
                deleted_files += 1

        # Sweep orphaned result files and unreferenced input files older than retention window.
        cutoff = current - self.retention_hours * 3600.0
        active_inputs = {
            os.path.abspath(rec.input_path)
            for rec in (
                *self.store.list_jobs(status="queued", limit=1000),
                *self.store.list_jobs(status="processing", limit=1000),
            )
            if rec.input_path
        }
        for directory, check_active in (
            (self.results_dir, False),
            (self.inputs_dir, True),
        ):
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                if not entry.is_file():
                    continue
                if check_active and os.path.abspath(str(entry)) in active_inputs:
                    continue
                try:
                    if entry.stat().st_mtime <= cutoff:
                        entry.unlink(missing_ok=True)
                        deleted_files += 1
                except OSError:
                    pass

        if deleted_jobs or deleted_files:
            logger.info(
                "Job cleanup finished: deleted_jobs=%d, deleted_files=%d",
                deleted_jobs,
                deleted_files,
            )
        return {"deleted_jobs": deleted_jobs, "deleted_files": deleted_files}

    def stats(self) -> dict[str, int]:
        return self.store.stats()

    async def _cleanup_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.cleanup_interval_seconds)
                await run_sync(self.run_cleanup_once)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Periodic job cleanup failed")

    async def _worker_loop(self, worker_id: int) -> None:
        while self._running:
            try:
                job = self.store.claim_next_queued()
                if job is None:
                    self._wakeup.clear()
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._wakeup.wait(), timeout=2.0)
                    continue
                await self._execute_job(job)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Job worker %d encountered an unexpected error", worker_id)
                await asyncio.sleep(0.5)

    async def _execute_job(self, job: JobRecord) -> None:
        job_id = job.job_id
        loop = asyncio.get_running_loop()

        def on_progress(stage: str, completed: int, total: int) -> None:
            pct = _stage_to_progress(stage, completed, total)
            loop.call_soon_threadsafe(self.store.update_progress, job_id, stage, pct)

        transcription_service = get_offline_transcription_service()
        inference_task: Optional[asyncio.Task[Any]] = None
        pipeline_cfg = job.options.get("pipeline")
        prompt_wav_to_cleanup: Optional[str] = (
            str(pipeline_cfg.get("tts_prompt_wav_path"))
            if isinstance(pipeline_cfg, dict) and pipeline_cfg.get("tts_prompt_wav_path")
            else None
        )
        normalized_prompt_wav: Optional[str] = None
        retained_monitor_wav: Optional[str] = (
            str(self.inputs_dir / f"{job_id}_mon16k.wav")
            if isinstance(pipeline_cfg, dict) and pipeline_cfg.get("enable_monitor")
            else None
        )
        try:
            asr_started = time.perf_counter()
            inference_task = await transcription_service.start_transcription(
                audio_data=None,
                uploaded_path=job.input_path,
                filename=job.filename,
                audio_address=job.audio_address,
                options=OfflineTranscriptionOptions(
                    sample_rate=16000,
                    hotwords=str(job.options.get("hotwords", "")),
                    enable_speaker_diarization=bool(
                        job.options.get("enable_speaker_diarization", True)
                    ),
                    word_timestamps=bool(job.options.get("word_timestamps", False)),
                    task_id=job_id,
                    progress_callback=on_progress,
                    retain_normalized_path=retained_monitor_wav,
                ),
            )
            self._active_tasks[job_id] = inference_task
            asr_result = await inference_task
            asr_elapsed_ms = (time.perf_counter() - asr_started) * 1000.0

            # If cancelled right as it finished, do not overwrite cancelled state.
            latest = self.store.get_job(job_id)
            if latest is None or latest.status == "cancelled":
                return

            if isinstance(pipeline_cfg, dict):
                from app.api.v1.common import prepare_prompt_wav_24k
                from app.services.pipeline import run_post_asr_pipeline

                asr_payload, _, _ = build_transcription_payload(
                    response_format=ResponseFormat.VERBOSE_JSON,
                    asr_result=asr_result,
                    audio_duration=asr_result.duration,
                    language=job.language,
                )
                tts_fmt = str(pipeline_cfg.get("tts_response_format") or "wav").lower()
                enable_tts = bool(pipeline_cfg.get("enable_tts", False))
                effective_prompt_wav = prompt_wav_to_cleanup
                if (
                    enable_tts
                    and prompt_wav_to_cleanup
                    and os.path.isfile(prompt_wav_to_cleanup)
                ):
                    try:
                        normalized_prompt_wav = await run_sync(
                            prepare_prompt_wav_24k, prompt_wav_to_cleanup
                        )
                        effective_prompt_wav = normalized_prompt_wav
                    except Exception:
                        effective_prompt_wav = prompt_wav_to_cleanup

                audio_out_path = (
                    str(self.results_dir / f"{job_id}.tts.{tts_fmt}")
                    if enable_tts
                    else None
                )
                monitor_audio_path = (
                    retained_monitor_wav
                    if retained_monitor_wav and os.path.isfile(retained_monitor_wav)
                    else job.input_path
                )
                payload, _, _ = await run_post_asr_pipeline(
                    asr_payload=asr_payload,
                    asr_elapsed_ms=asr_elapsed_ms,
                    audio_path=monitor_audio_path,
                    enable_translation=bool(pipeline_cfg.get("enable_translation", False)),
                    translation_direction=str(
                        pipeline_cfg.get("translation_direction") or "auto"
                    ),
                    translation_glossary=pipeline_cfg.get("translation_glossary") or {},
                    translation_context=str(pipeline_cfg.get("translation_context") or ""),
                    translate_segments=bool(pipeline_cfg.get("translate_segments", True)),
                    enable_text_correction=bool(
                        pipeline_cfg.get("enable_text_correction", False)
                    ),
                    text_correction_scene=str(pipeline_cfg.get("monitor_scene") or "general"),
                    enable_tts=enable_tts,
                    tts_source=str(pipeline_cfg.get("tts_source") or "auto"),
                    tts_voice=pipeline_cfg.get("tts_voice"),
                    tts_prompt_wav_path=effective_prompt_wav,
                    tts_prompt_text=str(pipeline_cfg.get("tts_prompt_text") or ""),
                    tts_instruct=str(pipeline_cfg.get("tts_instruct") or ""),
                    tts_speed=float(pipeline_cfg.get("tts_speed", 1.0)),
                    tts_auto_prosody=bool(
                        pipeline_cfg.get("tts_auto_prosody", False)
                    ),
                    tts_response_format=tts_fmt,
                    enable_monitor=bool(pipeline_cfg.get("enable_monitor", False)),
                    monitor_enable_jev=bool(pipeline_cfg.get("monitor_enable_jev", True)),
                    monitor_enable_llm_review=bool(
                        pipeline_cfg.get("monitor_enable_llm_review", False)
                    ),
                    monitor_scene=str(pipeline_cfg.get("monitor_scene") or "general"),
                    monitor_alert_threshold=str(
                        pipeline_cfg.get("monitor_alert_threshold") or "medium"
                    ),
                    monitor_webhook_url=pipeline_cfg.get("monitor_webhook_url"),
                    monitor_source="offline",
                    monitor_job_id=job_id,
                    audio_output_path=audio_out_path,
                    audio_url=f"/v1/pipeline/jobs/{job_id}/audio" if enable_tts else None,
                    include_audio_base64=False,
                    progress_callback=lambda st, pct: self.store.update_progress(
                        job_id, st, pct
                    ),
                )
            else:
                fmt = ResponseFormat(job.response_format)
                payload, _, _ = build_transcription_payload(
                    response_format=fmt,
                    asr_result=asr_result,
                    audio_duration=asr_result.duration,
                    language=job.language,
                )

            result_path = str(self.results_dir / f"{job_id}.json")
            with open(result_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)

            completed_record = self.store.complete_job(
                job_id, result_path=result_path, duration_sec=asr_result.duration
            )
            if completed_record and completed_record.webhook_url:
                self._enqueue_webhook(completed_record, payload=payload)
        except asyncio.CancelledError:
            latest = self.store.get_job(job_id)
            if latest and latest.status != "cancelled":
                self.store.mark_cancelled(job_id)
            if not self._running:
                raise
        except Exception as exc:
            logger.exception("Async ASR job %s failed", job_id)
            failed_record = self.store.fail_job(job_id, str(exc))
            if failed_record and failed_record.webhook_url:
                self._enqueue_webhook(failed_record, payload=None)
        finally:
            self._active_tasks.pop(job_id, None)
            if job.input_path and os.path.exists(job.input_path):
                cleanup_temp_file(job.input_path)
            if prompt_wav_to_cleanup and os.path.exists(prompt_wav_to_cleanup):
                cleanup_temp_file(prompt_wav_to_cleanup)
            if normalized_prompt_wav and os.path.exists(normalized_prompt_wav):
                cleanup_temp_file(normalized_prompt_wav)
            if retained_monitor_wav and os.path.exists(retained_monitor_wav):
                cleanup_temp_file(retained_monitor_wav)

    def _enqueue_webhook(self, record: JobRecord, *, payload: Any) -> None:
        """Enqueue webhook delivery asynchronously so ASR workers never block on callbacks."""
        try:
            self._webhook_queue.put_nowait((record, payload))
        except asyncio.QueueFull:
            logger.warning(
                "Webhook queue is full; dropping callback for job %s", record.job_id
            )
            self.store.update_webhook_status(record.job_id, "failed")

    async def _webhook_loop(self, worker_id: int) -> None:
        while self._running:
            try:
                record, payload = await self._webhook_queue.get()
                try:
                    await self._deliver_webhook(record, payload=payload)
                finally:
                    self._webhook_queue.task_done()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception(
                    "Webhook worker %d encountered an unexpected error", worker_id
                )

    async def _deliver_webhook(
        self, record: JobRecord, *, payload: Any
    ) -> None:
        if not record.webhook_url:
            return
        body = json.dumps(
            {
                "event": f"asr.job.{record.status}",
                "job": record.to_public_dict(),
                "result": payload,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if settings.JOB_WEBHOOK_SECRET:
            sig = hmac.new(
                settings.JOB_WEBHOOK_SECRET.encode("utf-8"), body, hashlib.sha256
            ).hexdigest()
            headers["X-AsrServe-Signature"] = f"sha256={sig}"

        def _post() -> None:
            response = requests.post(
                record.webhook_url,
                data=body,
                headers=headers,
                timeout=settings.JOB_WEBHOOK_TIMEOUT_SECONDS,
            )
            response.raise_for_status()

        for attempt in range(3):
            try:
                await run_sync(_post)
                self.store.update_webhook_status(record.job_id, "delivered")
                return
            except Exception as exc:
                logger.warning(
                    "Webhook delivery failed for %s (attempt %d/3): %s",
                    record.job_id,
                    attempt + 1,
                    exc,
                )
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
        self.store.update_webhook_status(record.job_id, "failed")


_job_manager: Optional[AsyncJobManager] = None


def get_job_manager() -> AsyncJobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = AsyncJobManager()
    return _job_manager


def reset_job_manager_for_tests(manager: Optional[AsyncJobManager] = None) -> None:
    global _job_manager
    _job_manager = manager
