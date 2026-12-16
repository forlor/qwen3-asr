"""Phase 2 tests: SQLite async job queue, progress tracking, webhooks, cancellation, and retention cleanup."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import api_router
from app.core.config import settings
from app.services.asr.engines import ASRFullResult, ASRSegmentResult
from app.services.jobs import AsyncJobManager, reset_job_manager_for_tests


class Phase2AsyncJobsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "jobs.db")
        self.storage_dir = str(Path(self.tmpdir.name) / "job_files")
        self.manager = AsyncJobManager(
            db_path=self.db_path,
            storage_dir=self.storage_dir,
            max_workers=2,
            retention_hours=24.0,
            max_completed_records=3,
            cleanup_interval_seconds=60,
        )
        reset_job_manager_for_tests(self.manager)

    async def asyncTearDown(self) -> None:
        await self.manager.stop()
        reset_job_manager_for_tests(None)
        self.tmpdir.cleanup()

    async def test_submit_progress_completion_and_webhook(self) -> None:
        result = ASRFullResult(
            text="你好世界",
            segments=[ASRSegmentResult("你好世界", 0.0, 2.5, "说话人1")],
            duration=2.5,
        )
        webhook_calls: list[dict[str, object]] = []

        def fake_post(url, data, headers, timeout):
            webhook_calls.append({"url": url, "data": data, "headers": headers})
            resp = Mock()
            resp.raise_for_status = Mock()
            return resp

        async def fake_start_transcription(**kwargs):
            options = kwargs["options"]

            async def run():
                if options.progress_callback:
                    options.progress_callback("preparing", 1, 1)
                    options.progress_callback("recognizing", 1, 2)
                    options.progress_callback("recognizing", 2, 2)
                    options.progress_callback("punctuating", 1, 1)
                await asyncio.sleep(0.02)
                return result

            return asyncio.create_task(run())

        fake_service = SimpleNamespace(
            start_transcription=AsyncMock(side_effect=fake_start_transcription)
        )

        with (
            patch.object(settings, "JOB_WEBHOOK_SECRET", "top-secret"),
            patch(
                "app.services.jobs.manager.get_offline_transcription_service",
                return_value=fake_service,
            ),
            patch("app.services.jobs.manager.requests.post", side_effect=fake_post),
        ):
            await self.manager.start()
            record = await self.manager.submit_job(
                audio_address="https://example.test/meeting.wav",
                hotwords="Languages: zh\nAsrServe",
                webhook_url="https://hooks.example.test/asr",
            )
            self.assertEqual(record.status, "queued")

            # Wait for completion and webhook delivery.
            for _ in range(100):
                current = self.manager.get_job(record.job_id)
                if (
                    current
                    and current.status == "completed"
                    and current.webhook_status != "pending"
                ):
                    break
                await asyncio.sleep(0.02)

            current = self.manager.get_job(record.job_id)
            assert current is not None
            self.assertEqual(current.status, "completed")
            self.assertEqual(current.progress, 100)
            self.assertEqual(current.duration_sec, 2.5)
            self.assertEqual(current.webhook_status, "delivered")

            payload = self.manager.load_result(current)
            self.assertEqual(payload["text"], "你好世界")
            self.assertEqual(len(webhook_calls), 1)
            expected_sig = hmac.new(
                b"top-secret", webhook_calls[0]["data"], hashlib.sha256
            ).hexdigest()
            self.assertEqual(
                webhook_calls[0]["headers"]["X-AsrServe-Signature"],
                f"sha256={expected_sig}",
            )

    async def test_retention_and_max_records_cleanup_prevents_db_bloat(self) -> None:
        now = time.time()
        # Create 5 completed jobs (max_completed_records=3) and 1 old expired job, plus 1 active queued job.
        for idx in range(5):
            rec = self.manager.store.create_job(
                job_id=f"job-done-{idx}",
                filename=f"f{idx}.wav",
                audio_address="https://example.test/a.wav",
                input_path=None,
                options={},
                response_format="json",
                language="zh",
                webhook_url=None,
            )
            self.manager.store.claim_next_queued()
            res_path = Path(self.storage_dir) / "results" / f"{rec.job_id}.json"
            res_path.write_text('{"text": "ok"}', encoding="utf-8")
            self.manager.store.complete_job(
                rec.job_id, result_path=str(res_path), duration_sec=1.0
            )
            # Stagger finished_at timestamps; job-done-0 is 48 hours old (expired).
            finished_ts = now - (48 * 3600 if idx == 0 else (5 - idx) * 60)
            with self.manager.store._lock:
                self.manager.store._conn.execute(
                    "UPDATE asr_jobs SET finished_at = ? WHERE job_id = ?",
                    (finished_ts, rec.job_id),
                )

        queued = self.manager.store.create_job(
            job_id="job-queued-active",
            filename="q.wav",
            audio_address="https://example.test/q.wav",
            input_path=None,
            options={},
            response_format="json",
            language=None,
            webhook_url=None,
        )

        outcome = self.manager.run_cleanup_once(now=now)
        # 1 expired (job-done-0) + 1 overflow (job-done-1) -> 2 deleted, keeping newest 3 completed + 1 queued.
        self.assertEqual(outcome["deleted_jobs"], 2)
        self.assertEqual(outcome["deleted_files"], 2)
        self.assertIsNone(self.manager.get_job("job-done-0"))
        self.assertIsNone(self.manager.get_job("job-done-1"))
        self.assertFalse((Path(self.storage_dir) / "results" / "job-done-0.json").exists())
        self.assertFalse((Path(self.storage_dir) / "results" / "job-done-1.json").exists())
        self.assertIsNotNone(self.manager.get_job("job-done-2"))
        self.assertIsNotNone(self.manager.get_job("job-done-4"))
        self.assertIsNotNone(self.manager.get_job(queued.job_id))

    async def test_recover_interrupted_processing_jobs_on_startup(self) -> None:
        self.manager.store.create_job(
            job_id="job-stale",
            filename="a.wav",
            audio_address="https://example.test/a.wav",
            input_path=None,
            options={},
            response_format="json",
            language=None,
            webhook_url=None,
        )
        self.manager.store.claim_next_queued()
        recovered = self.manager.store.recover_interrupted_jobs()
        self.assertEqual([r.job_id for r in recovered], ["job-stale"])
        stale = self.manager.get_job("job-stale")
        assert stale is not None
        self.assertEqual(stale.status, "failed")
        self.assertIn("restart", stale.error_message or "")

    async def test_cancel_queued_job_and_http_endpoints(self) -> None:
        app = FastAPI()
        app.include_router(api_router)
        client = TestClient(app)

        with patch.object(settings, "API_KEY", None):
            resp = client.post(
                "/v1/asr/jobs",
                files={"file": ("demo.wav", b"RIFF1234WAVEabcd", "audio/wav")},
                data={"language": "zh", "response_format": "json"},
            )
            self.assertEqual(resp.status_code, 202, resp.text)
            job_id = resp.json()["job_id"]

            list_resp = client.get("/v1/asr/jobs")
            self.assertEqual(list_resp.status_code, 200)
            self.assertEqual(list_resp.json()["stats"]["queued"], 1)

            get_resp = client.get(f"/v1/asr/jobs/{job_id}")
            self.assertEqual(get_resp.status_code, 200)
            self.assertEqual(get_resp.json()["status"], "queued")

            cancel_resp = client.delete(f"/v1/asr/jobs/{job_id}")
            self.assertEqual(cancel_resp.status_code, 200)
            self.assertEqual(cancel_resp.json()["action"], "cancelled")
            self.assertEqual(self.manager.get_job(job_id).status, "cancelled")

            delete_resp = client.delete(f"/v1/asr/jobs/{job_id}")
            self.assertEqual(delete_resp.status_code, 200)
            self.assertEqual(delete_resp.json()["action"], "deleted")
            self.assertIsNone(self.manager.get_job(job_id))

            cleanup_resp = client.post("/v1/asr/jobs/cleanup")
            self.assertEqual(cleanup_resp.status_code, 200)
            self.assertIn("deleted_jobs", cleanup_resp.json())

    async def test_slow_webhook_does_not_block_next_asr_job(self) -> None:
        """With max_workers=1, a slow/hanging webhook on job 1 must NOT delay job 2."""
        import threading

        single_worker_dir = tempfile.TemporaryDirectory()
        self.addCleanup(single_worker_dir.cleanup)
        mgr = AsyncJobManager(
            db_path=str(Path(single_worker_dir.name) / "single.db"),
            storage_dir=str(Path(single_worker_dir.name) / "files"),
            max_workers=1,
            retention_hours=168.0,
            max_completed_records=1000000,
        )
        webhook_started = threading.Event()
        release_webhook = threading.Event()

        def slow_post(url, data, headers, timeout):
            webhook_started.set()
            release_webhook.wait(5.0)
            resp = Mock()
            resp.raise_for_status = Mock()
            return resp

        async def fast_start_transcription(**kwargs):
            async def run():
                return ASRFullResult("ok", [ASRSegmentResult("ok", 0.0, 1.0)], 1.0)

            return asyncio.create_task(run())

        fake_service = SimpleNamespace(
            start_transcription=AsyncMock(side_effect=fast_start_transcription)
        )
        try:
            with (
                patch(
                    "app.services.jobs.manager.get_offline_transcription_service",
                    return_value=fake_service,
                ),
                patch("app.services.jobs.manager.requests.post", side_effect=slow_post),
            ):
                await mgr.start()
                j1 = await mgr.submit_job(
                    audio_address="https://example.test/1.wav",
                    webhook_url="https://slow.example.test/cb",
                )
                j2 = await mgr.submit_job(
                    audio_address="https://example.test/2.wav",
                )
                # Wait for job 1's webhook to start blocking, and assert job 2 finishes WHILE job 1's webhook is still blocked!
                for _ in range(100):
                    r2 = mgr.get_job(j2.job_id)
                    if r2 and r2.status == "completed":
                        break
                    await asyncio.sleep(0.02)
                r1 = mgr.get_job(j1.job_id)
                r2 = mgr.get_job(j2.job_id)
                assert r1 is not None and r2 is not None
                self.assertEqual(r1.status, "completed")
                self.assertEqual(r2.status, "completed")
                self.assertEqual(r1.webhook_status, "pending")  # Still blocked in webhook worker!

                release_webhook.set()
                for _ in range(100):
                    r1 = mgr.get_job(j1.job_id)
                    if r1 and r1.webhook_status == "delivered":
                        break
                    await asyncio.sleep(0.02)
                self.assertEqual(mgr.get_job(j1.job_id).webhook_status, "delivered")
        finally:
            release_webhook.set()
            await mgr.stop()


if __name__ == "__main__":
    unittest.main()
