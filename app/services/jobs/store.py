"""SQLite-backed job store with WAL mode and automatic retention cleanup."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

TERMINAL_STATUSES = ("completed", "failed", "cancelled")


@dataclass
class JobRecord:
    job_id: str
    status: str
    stage: str
    progress: int
    filename: Optional[str]
    audio_address: Optional[str]
    input_path: Optional[str]
    options: dict[str, Any]
    response_format: str
    language: Optional[str]
    webhook_url: Optional[str]
    webhook_status: str
    result_path: Optional[str]
    error_message: Optional[str]
    duration_sec: Optional[float]
    created_at: float
    started_at: Optional[float]
    finished_at: Optional[float]
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "filename": self.filename,
            "response_format": self.response_format,
            "language": self.language,
            "webhook_status": self.webhook_status,
            "error_message": self.error_message,
            "duration_sec": self.duration_sec,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "updated_at": self.updated_at,
        }


def _row_to_record(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=row["job_id"],
        status=row["status"],
        stage=row["stage"],
        progress=int(row["progress"]),
        filename=row["filename"],
        audio_address=row["audio_address"],
        input_path=row["input_path"],
        options=json.loads(row["options_json"]),
        response_format=row["response_format"],
        language=row["language"],
        webhook_url=row["webhook_url"],
        webhook_status=row["webhook_status"],
        result_path=row["result_path"],
        error_message=row["error_message"],
        duration_sec=row["duration_sec"],
        created_at=float(row["created_at"]),
        started_at=float(row["started_at"]) if row["started_at"] is not None else None,
        finished_at=(
            float(row["finished_at"]) if row["finished_at"] is not None else None
        ),
        updated_at=float(row["updated_at"]),
    )


class SQLiteJobStore:
    """Thread-safe SQLite store for offline ASR jobs with bounded disk footprint."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path,
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,  # explicit transactions
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS asr_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    filename TEXT,
                    audio_address TEXT,
                    input_path TEXT,
                    options_json TEXT NOT NULL,
                    response_format TEXT NOT NULL,
                    language TEXT,
                    webhook_url TEXT,
                    webhook_status TEXT NOT NULL DEFAULT 'none',
                    result_path TEXT,
                    error_message TEXT,
                    duration_sec REAL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_asr_jobs_status_created ON asr_jobs(status, created_at);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_asr_jobs_finished ON asr_jobs(finished_at);"
            )

    def close(self) -> None:
        with self._lock:
            if not getattr(self, "_closed", False):
                self._conn.close()
                self._closed = True

    def create_job(
        self,
        *,
        job_id: str,
        filename: Optional[str],
        audio_address: Optional[str],
        input_path: Optional[str],
        options: dict[str, Any],
        response_format: str,
        language: Optional[str],
        webhook_url: Optional[str],
    ) -> JobRecord:
        now = time.time()
        webhook_status = "pending" if webhook_url else "none"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO asr_jobs (
                        job_id, status, stage, progress, filename, audio_address,
                        input_path, options_json, response_format, language,
                        webhook_url, webhook_status, result_path, error_message,
                        duration_sec, created_at, started_at, finished_at, updated_at
                    ) VALUES (?, 'queued', 'queued', 0, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, NULL, NULL, ?)
                    """,
                    (
                        job_id,
                        filename,
                        audio_address,
                        input_path,
                        json.dumps(options, ensure_ascii=False),
                        response_format,
                        language,
                        webhook_url,
                        webhook_status,
                        now,
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute(
                "SELECT * FROM asr_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert row is not None
            return _row_to_record(row)

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM asr_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _row_to_record(row) if row is not None else None

    def list_jobs(
        self, *, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> list[JobRecord]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM asr_jobs WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (status, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM asr_jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            return [_row_to_record(row) for row in rows]

    def claim_next_queued(self) -> Optional[JobRecord]:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM asr_jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return None
                job_id = row["job_id"]
                self._conn.execute(
                    """
                    UPDATE asr_jobs
                    SET status = 'processing', stage = 'preparing', progress = 5,
                        started_at = ?, updated_at = ?
                    WHERE job_id = ? AND status = 'queued'
                    """,
                    (now, now, job_id),
                )
                updated = self._conn.execute(
                    "SELECT * FROM asr_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                return _row_to_record(updated) if updated is not None else None
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def update_progress(self, job_id: str, stage: str, progress: int) -> None:
        now = time.time()
        clamped = max(0, min(99, int(progress)))
        with self._lock:
            self._conn.execute(
                """
                UPDATE asr_jobs
                SET stage = ?, progress = MAX(progress, ?), updated_at = ?
                WHERE job_id = ? AND status = 'processing'
                """,
                (stage, clamped, now, job_id),
            )

    def complete_job(
        self, job_id: str, *, result_path: str, duration_sec: float
    ) -> Optional[JobRecord]:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE asr_jobs
                SET status = 'completed', stage = 'completed', progress = 100,
                    result_path = ?, input_path = NULL, duration_sec = ?,
                    finished_at = ?, updated_at = ?
                WHERE job_id = ? AND status = 'processing'
                """,
                (result_path, duration_sec, now, now, job_id),
            )
            return self.get_job(job_id)

    def fail_job(self, job_id: str, error_message: str) -> Optional[JobRecord]:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE asr_jobs
                SET status = 'failed', stage = 'failed',
                    input_path = NULL, error_message = ?,
                    finished_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'processing')
                """,
                (error_message[:2000], now, now, job_id),
            )
            return self.get_job(job_id)

    def mark_cancelled(self, job_id: str) -> Optional[JobRecord]:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE asr_jobs
                SET status = 'cancelled', stage = 'cancelled',
                    input_path = NULL, finished_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'processing')
                """,
                (now, now, job_id),
            )
            return self.get_job(job_id)

    def delete_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            record = self.get_job(job_id)
            if record is None:
                return None
            self._conn.execute("DELETE FROM asr_jobs WHERE job_id = ?", (job_id,))
            return record

    def update_webhook_status(self, job_id: str, status: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE asr_jobs SET webhook_status = ?, updated_at = ? WHERE job_id = ?",
                (status, now, job_id),
            )

    def recover_interrupted_jobs(self) -> list[JobRecord]:
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM asr_jobs WHERE status = 'processing'"
            ).fetchall()
            records = [_row_to_record(row) for row in rows]
            if records:
                self._conn.execute(
                    """
                    UPDATE asr_jobs
                    SET status = 'failed', stage = 'failed', input_path = NULL,
                        error_message = 'Interrupted by server restart',
                        finished_at = ?, updated_at = ?
                    WHERE status = 'processing'
                    """,
                    (now, now),
                )
            return records

    def cleanup_expired_jobs(
        self,
        *,
        retention_hours: float,
        max_completed_records: int,
        now: Optional[float] = None,
    ) -> tuple[int, list[str]]:
        """Purge expired terminal jobs and enforce hard record cap to prevent DB bloat."""
        current = now if now is not None else time.time()
        cutoff = current - retention_hours * 3600.0
        paths_to_remove: list[str] = []
        deleted_ids: list[str] = []

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                expired_rows = self._conn.execute(
                    """
                    SELECT job_id, input_path, result_path
                    FROM asr_jobs
                    WHERE status IN ('completed', 'failed', 'cancelled')
                      AND COALESCE(finished_at, updated_at) <= ?
                    """,
                    (cutoff,),
                ).fetchall()
                for row in expired_rows:
                    deleted_ids.append(row["job_id"])
                    if row["input_path"]:
                        paths_to_remove.append(row["input_path"])
                    if row["result_path"]:
                        paths_to_remove.append(row["result_path"])

                if deleted_ids:
                    placeholders = ",".join("?" for _ in deleted_ids)
                    self._conn.execute(
                        f"DELETE FROM asr_jobs WHERE job_id IN ({placeholders})",
                        deleted_ids,
                    )

                # Enforce hard cap on remaining terminal records (keep newest N).
                overflow_rows = self._conn.execute(
                    """
                    SELECT job_id, input_path, result_path
                    FROM asr_jobs
                    WHERE status IN ('completed', 'failed', 'cancelled')
                    ORDER BY COALESCE(finished_at, updated_at) DESC
                    LIMIT -1 OFFSET ?
                    """,
                    (max(0, int(max_completed_records)),),
                ).fetchall()
                overflow_ids = [row["job_id"] for row in overflow_rows]
                for row in overflow_rows:
                    if row["input_path"]:
                        paths_to_remove.append(row["input_path"])
                    if row["result_path"]:
                        paths_to_remove.append(row["result_path"])
                if overflow_ids:
                    placeholders = ",".join("?" for _ in overflow_ids)
                    self._conn.execute(
                        f"DELETE FROM asr_jobs WHERE job_id IN ({placeholders})",
                        overflow_ids,
                    )
                    deleted_ids.extend(overflow_ids)

                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

            if deleted_ids:
                # Reclaim pages and truncate WAL so disk footprint stays bounded.
                self._conn.execute("PRAGMA incremental_vacuum(200);")
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

        return len(deleted_ids), paths_to_remove

    def stats(self) -> dict[str, int]:
        counts = {
            "queued": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
        }
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM asr_jobs GROUP BY status"
            ).fetchall()
            for row in rows:
                counts[row["status"]] = int(row["cnt"])
        return counts
