"""SQLite-backed store for registered TTS voices and staged dialogue voice extractions."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class VoiceRecord:
    voice_id: str
    name: str
    role: str
    tenant: str
    language: str
    prompt_text: str
    sample_path: str
    duration_sec: float
    source_type: str
    metadata: dict[str, Any]
    created_at: float
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "role": self.role,
            "tenant": self.tenant,
            "language": self.language,
            "prompt_text": self.prompt_text,
            "duration_sec": round(self.duration_sec, 3),
            "source_type": self.source_type,
            "sample_url": f"/v1/voices/{self.voice_id}/sample",
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class VoiceExtractionRecord:
    extract_id: str
    tenant: str
    status: str
    audio_duration_sec: float
    target_role: Optional[str]
    candidates: list[dict[str, Any]]
    dialogue_preview: list[dict[str, Any]]
    auto_registered_voice_id: Optional[str]
    metadata: dict[str, Any]
    created_at: float
    expires_at: float
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        public_candidates = []
        for cand in self.candidates:
            item = {k: v for k, v in cand.items() if k != "sample_path"}
            speaker = item.get("speaker_label", "")
            item["sample_url"] = (
                f"/v1/voices/extract/{self.extract_id}/candidates/{speaker}/sample"
                if cand.get("sample_path")
                else None
            )
            public_candidates.append(item)
        return {
            "extract_id": self.extract_id,
            "tenant": self.tenant,
            "status": self.status,
            "audio_duration_sec": round(self.audio_duration_sec, 3),
            "target_role": self.target_role,
            "candidates": public_candidates,
            "dialogue_preview": self.dialogue_preview,
            "auto_registered_voice_id": self.auto_registered_voice_id,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "updated_at": self.updated_at,
        }


def _row_to_voice(row: sqlite3.Row) -> VoiceRecord:
    return VoiceRecord(
        voice_id=row["voice_id"],
        name=row["name"],
        role=row["role"],
        tenant=row["tenant"],
        language=row["language"],
        prompt_text=row["prompt_text"],
        sample_path=row["sample_path"],
        duration_sec=float(row["duration_sec"]),
        source_type=row["source_type"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_extraction(row: sqlite3.Row) -> VoiceExtractionRecord:
    return VoiceExtractionRecord(
        extract_id=row["extract_id"],
        tenant=row["tenant"],
        status=row["status"],
        audio_duration_sec=float(row["audio_duration_sec"]),
        target_role=row["target_role"],
        candidates=json.loads(row["candidates_json"] or "[]"),
        dialogue_preview=json.loads(row["dialogue_preview_json"] or "[]"),
        auto_registered_voice_id=row["auto_registered_voice_id"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
        updated_at=float(row["updated_at"]),
    )


class SQLiteVoiceStore:
    """Thread-safe SQLite store (WAL mode) for voices and staged dialogue extractions."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            db_path,
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,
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
                CREATE TABLE IF NOT EXISTS voices (
                    voice_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'custom',
                    tenant TEXT NOT NULL DEFAULT 'default',
                    language TEXT NOT NULL DEFAULT 'zh',
                    prompt_text TEXT NOT NULL DEFAULT '',
                    sample_path TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    source_type TEXT NOT NULL DEFAULT 'upload',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_voices_role_created ON voices(role, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_voices_tenant ON voices(tenant);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS voice_extractions (
                    extract_id TEXT PRIMARY KEY,
                    tenant TEXT NOT NULL DEFAULT 'default',
                    status TEXT NOT NULL,
                    audio_duration_sec REAL NOT NULL DEFAULT 0.0,
                    target_role TEXT,
                    candidates_json TEXT NOT NULL DEFAULT '[]',
                    dialogue_preview_json TEXT NOT NULL DEFAULT '[]',
                    auto_registered_voice_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_voice_extractions_expires ON voice_extractions(expires_at);"
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def create_voice(
        self,
        *,
        voice_id: str,
        name: str,
        role: str,
        tenant: str,
        language: str,
        prompt_text: str,
        sample_path: str,
        duration_sec: float,
        source_type: str = "upload",
        metadata: Optional[dict[str, Any]] = None,
    ) -> VoiceRecord:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO voices (
                        voice_id, name, role, tenant, language, prompt_text,
                        sample_path, duration_sec, source_type, metadata_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        voice_id,
                        name,
                        role,
                        tenant,
                        language,
                        prompt_text,
                        sample_path,
                        float(duration_sec),
                        source_type,
                        json.dumps(metadata or {}, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute(
                "SELECT * FROM voices WHERE voice_id = ?", (voice_id,)
            ).fetchone()
            assert row is not None
            return _row_to_voice(row)

    def get_voice(self, voice_id: str) -> Optional[VoiceRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM voices WHERE voice_id = ?", (voice_id,)
            ).fetchone()
            return _row_to_voice(row) if row is not None else None

    def list_voices(
        self,
        *,
        role: Optional[str] = None,
        tenant: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VoiceRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if role:
            clauses.append("role = ?")
            params.append(role)
        if tenant:
            clauses.append("tenant = ?")
            params.append(tenant)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM voices {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                tuple(params),
            ).fetchall()
            return [_row_to_voice(row) for row in rows]

    def delete_voice(self, voice_id: str) -> Optional[VoiceRecord]:
        with self._lock:
            record = self.get_voice(voice_id)
            if record is None:
                return None
            self._conn.execute("DELETE FROM voices WHERE voice_id = ?", (voice_id,))
            return record

    def count_voices(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM voices").fetchone()
            return int(row["cnt"]) if row is not None else 0

    def update_voice(
        self,
        voice_id: str,
        *,
        name: Optional[str] = None,
        role: Optional[str] = None,
        prompt_text: Optional[str] = None,
        duration_sec: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[VoiceRecord]:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if role is not None:
            updates.append("role = ?")
            params.append(role)
        if prompt_text is not None:
            updates.append("prompt_text = ?")
            params.append(prompt_text)
        if duration_sec is not None:
            updates.append("duration_sec = ?")
            params.append(float(duration_sec))
        if metadata is not None:
            updates.append("metadata_json = ?")
            params.append(json.dumps(metadata, ensure_ascii=False))
        if not updates:
            return self.get_voice(voice_id)

        updates.append("updated_at = ?")
        params.append(time.time())
        params.append(voice_id)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._conn.execute(
                    f"UPDATE voices SET {', '.join(updates)} WHERE voice_id = ?",
                    tuple(params),
                )
                if cur.rowcount == 0:
                    self._conn.execute("ROLLBACK;")
                    return None
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute(
                "SELECT * FROM voices WHERE voice_id = ?", (voice_id,)
            ).fetchone()
            return _row_to_voice(row) if row is not None else None

    def create_extraction(
        self,
        *,
        extract_id: str,
        tenant: str,
        status: str,
        audio_duration_sec: float,
        target_role: Optional[str],
        candidates: list[dict[str, Any]],
        dialogue_preview: list[dict[str, Any]],
        auto_registered_voice_id: Optional[str],
        metadata: Optional[dict[str, Any]],
        ttl_hours: float,
    ) -> VoiceExtractionRecord:
        now = time.time()
        expires_at = now + max(0.1, float(ttl_hours)) * 3600.0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO voice_extractions (
                        extract_id, tenant, status, audio_duration_sec, target_role,
                        candidates_json, dialogue_preview_json, auto_registered_voice_id,
                        metadata_json, created_at, expires_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        extract_id,
                        tenant,
                        status,
                        float(audio_duration_sec),
                        target_role,
                        json.dumps(candidates, ensure_ascii=False),
                        json.dumps(dialogue_preview, ensure_ascii=False),
                        auto_registered_voice_id,
                        json.dumps(metadata or {}, ensure_ascii=False),
                        now,
                        expires_at,
                        now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute(
                "SELECT * FROM voice_extractions WHERE extract_id = ?", (extract_id,)
            ).fetchone()
            assert row is not None
            return _row_to_extraction(row)

    def get_extraction(self, extract_id: str) -> Optional[VoiceExtractionRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM voice_extractions WHERE extract_id = ?", (extract_id,)
            ).fetchone()
            return _row_to_extraction(row) if row is not None else None

    def update_extraction(
        self,
        extract_id: str,
        *,
        status: Optional[str] = None,
        candidates: Optional[list[dict[str, Any]]] = None,
        auto_registered_voice_id: Optional[str] = None,
    ) -> Optional[VoiceExtractionRecord]:
        now = time.time()
        with self._lock:
            existing = self.get_extraction(extract_id)
            if existing is None:
                return None
            new_status = status if status is not None else existing.status
            new_candidates = (
                candidates if candidates is not None else existing.candidates
            )
            new_voice_id = (
                auto_registered_voice_id
                if auto_registered_voice_id is not None
                else existing.auto_registered_voice_id
            )
            self._conn.execute(
                """
                UPDATE voice_extractions
                SET status = ?, candidates_json = ?, auto_registered_voice_id = ?, updated_at = ?
                WHERE extract_id = ?
                """,
                (
                    new_status,
                    json.dumps(new_candidates, ensure_ascii=False),
                    new_voice_id,
                    now,
                    extract_id,
                ),
            )
            return self.get_extraction(extract_id)

    def cleanup_expired_extractions(
        self, *, now: Optional[float] = None
    ) -> tuple[int, list[str]]:
        """Remove expired staging extractions and return expired extract_ids for disk cleanup."""
        current = now if now is not None else time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = self._conn.execute(
                    "SELECT extract_id FROM voice_extractions WHERE expires_at <= ?",
                    (current,),
                ).fetchall()
                expired_ids = [row["extract_id"] for row in rows]
                if expired_ids:
                    placeholders = ",".join("?" for _ in expired_ids)
                    self._conn.execute(
                        f"DELETE FROM voice_extractions WHERE extract_id IN ({placeholders})",
                        expired_ids,
                    )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            return len(expired_ids), expired_ids
