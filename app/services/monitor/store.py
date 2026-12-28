"""SQLite-backed store (WAL mode) for monitoring keywords and risk alerts."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class KeywordRecord:
    keyword_id: str
    word: str
    category: str
    severity: str
    match_mode: str
    enabled: bool
    tenant: str
    description: str
    created_at: float
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "keyword_id": self.keyword_id,
            "word": self.word,
            "category": self.category,
            "severity": self.severity,
            "match_mode": self.match_mode,
            "enabled": self.enabled,
            "tenant": self.tenant,
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class AlertRecord:
    alert_id: str
    source: str
    session_id: Optional[str]
    job_id: Optional[str]
    tenant: str
    risk_level: str
    risk_score: float
    categories: list[str]
    summary: str
    transcript_excerpt: str
    keyword_hits: list[dict[str, Any]]
    jev_results: dict[str, Any]
    acoustic_features: dict[str, Any]
    llm_review: Optional[dict[str, Any]]
    start_sec: Optional[float]
    end_sec: Optional[float]
    evidence_path: Optional[str]
    status: str
    operator: Optional[str]
    note: str
    webhook_url: Optional[str]
    webhook_status: str
    metadata: dict[str, Any]
    created_at: float
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "source": self.source,
            "session_id": self.session_id,
            "job_id": self.job_id,
            "tenant": self.tenant,
            "risk_level": self.risk_level,
            "risk_score": round(float(self.risk_score), 2),
            "categories": self.categories,
            "summary": self.summary,
            "transcript_excerpt": self.transcript_excerpt,
            "keyword_hits": self.keyword_hits,
            "jev_results": self.jev_results,
            "acoustic_features": self.acoustic_features,
            "llm_review": self.llm_review,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "evidence_url": (
                f"/v1/monitor/alerts/{self.alert_id}/evidence"
                if self.evidence_path
                else None
            ),
            "status": self.status,
            "operator": self.operator,
            "note": self.note,
            "webhook_url": self.webhook_url,
            "webhook_status": self.webhook_status,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _row_to_keyword(row: sqlite3.Row) -> KeywordRecord:
    return KeywordRecord(
        keyword_id=row["keyword_id"],
        word=row["word"],
        category=row["category"],
        severity=row["severity"],
        match_mode=row["match_mode"],
        enabled=bool(row["enabled"]),
        tenant=row["tenant"],
        description=row["description"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
    return AlertRecord(
        alert_id=row["alert_id"],
        source=row["source"],
        session_id=row["session_id"],
        job_id=row["job_id"],
        tenant=row["tenant"],
        risk_level=row["risk_level"],
        risk_score=float(row["risk_score"]),
        categories=json.loads(row["categories_json"] or "[]"),
        summary=row["summary"],
        transcript_excerpt=row["transcript_excerpt"],
        keyword_hits=json.loads(row["keyword_hits_json"] or "[]"),
        jev_results=json.loads(row["jev_results_json"] or "{}"),
        acoustic_features=json.loads(row["acoustic_features_json"] or "{}"),
        llm_review=json.loads(row["llm_review_json"]) if row["llm_review_json"] else None,
        start_sec=float(row["start_sec"]) if row["start_sec"] is not None else None,
        end_sec=float(row["end_sec"]) if row["end_sec"] is not None else None,
        evidence_path=row["evidence_path"],
        status=row["status"],
        operator=row["operator"],
        note=row["note"] or "",
        webhook_url=row["webhook_url"],
        webhook_status=row["webhook_status"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


class SQLiteMonitorStore:
    """Thread-safe SQLite store (WAL mode) for sensitive keywords and risk alerts."""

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
                CREATE TABLE IF NOT EXISTS monitor_keywords (
                    keyword_id TEXT PRIMARY KEY,
                    word TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    severity TEXT NOT NULL DEFAULT 'high',
                    match_mode TEXT NOT NULL DEFAULT 'both',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    tenant TEXT NOT NULL DEFAULT 'default',
                    description TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(word, tenant)
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_monitor_kw_cat ON monitor_keywords(category, enabled);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monitor_alerts (
                    alert_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT 'offline',
                    session_id TEXT,
                    job_id TEXT,
                    tenant TEXT NOT NULL DEFAULT 'default',
                    risk_level TEXT NOT NULL,
                    risk_score REAL NOT NULL DEFAULT 0.0,
                    categories_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    transcript_excerpt TEXT NOT NULL DEFAULT '',
                    keyword_hits_json TEXT NOT NULL DEFAULT '[]',
                    jev_results_json TEXT NOT NULL DEFAULT '{}',
                    acoustic_features_json TEXT NOT NULL DEFAULT '{}',
                    llm_review_json TEXT,
                    start_sec REAL,
                    end_sec REAL,
                    evidence_path TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    operator TEXT,
                    note TEXT NOT NULL DEFAULT '',
                    webhook_url TEXT,
                    webhook_status TEXT NOT NULL DEFAULT 'none',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_monitor_alerts_status_created "
                "ON monitor_alerts(status, created_at DESC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_monitor_alerts_level_created "
                "ON monitor_alerts(risk_level, created_at DESC);"
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    # ---- Keywords ----

    def count_keywords(self, *, enabled_only: bool = True) -> int:
        with self._lock:
            sql = (
                "SELECT COUNT(*) AS cnt FROM monitor_keywords WHERE enabled = 1"
                if enabled_only
                else "SELECT COUNT(*) AS cnt FROM monitor_keywords"
            )
            row = self._conn.execute(sql).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def upsert_keyword(
        self,
        *,
        word: str,
        category: str = "general",
        severity: str = "high",
        match_mode: str = "both",
        enabled: bool = True,
        tenant: str = "default",
        description: str = "",
        keyword_id: Optional[str] = None,
    ) -> KeywordRecord:
        cleaned_word = word.strip()
        if not cleaned_word:
            raise ValueError("Keyword word cannot be empty")
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT keyword_id FROM monitor_keywords WHERE word = ? AND tenant = ?",
                    (cleaned_word, tenant),
                ).fetchone()
                if existing is not None:
                    kid = existing["keyword_id"]
                    self._conn.execute(
                        """
                        UPDATE monitor_keywords
                        SET category = ?, severity = ?, match_mode = ?, enabled = ?,
                            description = ?, updated_at = ?
                        WHERE keyword_id = ?
                        """,
                        (
                            category,
                            severity,
                            match_mode,
                            1 if enabled else 0,
                            description,
                            now,
                            kid,
                        ),
                    )
                else:
                    kid = keyword_id or f"kw_{uuid.uuid4().hex[:12]}"
                    self._conn.execute(
                        """
                        INSERT INTO monitor_keywords (
                            keyword_id, word, category, severity, match_mode,
                            enabled, tenant, description, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            kid,
                            cleaned_word,
                            category,
                            severity,
                            match_mode,
                            1 if enabled else 0,
                            tenant,
                            description,
                            now,
                            now,
                        ),
                    )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute(
                "SELECT * FROM monitor_keywords WHERE keyword_id = ?", (kid,)
            ).fetchone()
            assert row is not None
            return _row_to_keyword(row)

    def bulk_upsert_keywords(
        self, items: list[dict[str, Any]], *, default_tenant: str = "default"
    ) -> list[KeywordRecord]:
        records: list[KeywordRecord] = []
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                kids: list[str] = []
                for item in items:
                    word = str(item.get("word", "")).strip()
                    if not word:
                        continue
                    tenant = str(item.get("tenant") or default_tenant)
                    category = str(item.get("category") or "general")
                    severity = str(item.get("severity") or "high")
                    match_mode = str(item.get("match_mode") or "both")
                    enabled = 1 if item.get("enabled", True) else 0
                    description = str(item.get("description") or "")
                    existing = self._conn.execute(
                        "SELECT keyword_id FROM monitor_keywords WHERE word = ? AND tenant = ?",
                        (word, tenant),
                    ).fetchone()
                    if existing is not None:
                        kid = existing["keyword_id"]
                        self._conn.execute(
                            """
                            UPDATE monitor_keywords
                            SET category = ?, severity = ?, match_mode = ?, enabled = ?,
                                description = ?, updated_at = ?
                            WHERE keyword_id = ?
                            """,
                            (
                                category,
                                severity,
                                match_mode,
                                enabled,
                                description,
                                now,
                                kid,
                            ),
                        )
                    else:
                        kid = f"kw_{uuid.uuid4().hex[:12]}"
                        self._conn.execute(
                            """
                            INSERT INTO monitor_keywords (
                                keyword_id, word, category, severity, match_mode,
                                enabled, tenant, description, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                kid,
                                word,
                                category,
                                severity,
                                match_mode,
                                enabled,
                                tenant,
                                description,
                                now,
                                now,
                            ),
                        )
                    kids.append(kid)
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            for kid in kids:
                row = self._conn.execute(
                    "SELECT * FROM monitor_keywords WHERE keyword_id = ?", (kid,)
                ).fetchone()
                if row is not None:
                    records.append(_row_to_keyword(row))
        return records

    def get_keyword(self, keyword_id: str) -> Optional[KeywordRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM monitor_keywords WHERE keyword_id = ?", (keyword_id,)
            ).fetchone()
            return _row_to_keyword(row) if row is not None else None

    def list_keywords(
        self,
        *,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        enabled_only: bool = False,
        tenant: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[KeywordRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if enabled_only:
            clauses.append("enabled = 1")
        if tenant:
            clauses.append("tenant IN ('default', ?)")
            params.append(tenant)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM monitor_keywords {where} ORDER BY created_at ASC LIMIT ? OFFSET ?",
                tuple(params),
            ).fetchall()
            return [_row_to_keyword(r) for r in rows]

    def delete_keyword(self, keyword_id: str) -> Optional[KeywordRecord]:
        with self._lock:
            rec = self.get_keyword(keyword_id)
            if rec is None:
                return None
            self._conn.execute(
                "DELETE FROM monitor_keywords WHERE keyword_id = ?", (keyword_id,)
            )
            return rec

    # ---- Alerts ----

    def create_alert(
        self,
        *,
        alert_id: Optional[str] = None,
        source: str = "offline",
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
        tenant: str = "default",
        risk_level: str,
        risk_score: float,
        categories: list[str],
        summary: str,
        transcript_excerpt: str = "",
        keyword_hits: Optional[list[dict[str, Any]]] = None,
        jev_results: Optional[dict[str, Any]] = None,
        acoustic_features: Optional[dict[str, Any]] = None,
        llm_review: Optional[dict[str, Any]] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        evidence_path: Optional[str] = None,
        webhook_url: Optional[str] = None,
        webhook_status: str = "none",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AlertRecord:
        aid = alert_id or f"alert_{uuid.uuid4().hex[:16]}"
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO monitor_alerts (
                        alert_id, source, session_id, job_id, tenant,
                        risk_level, risk_score, categories_json, summary,
                        transcript_excerpt, keyword_hits_json, jev_results_json,
                        acoustic_features_json, llm_review_json,
                        start_sec, end_sec, evidence_path,
                        status, operator, note, webhook_url, webhook_status,
                        metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        source,
                        session_id,
                        job_id,
                        tenant,
                        risk_level,
                        float(risk_score),
                        json.dumps(categories, ensure_ascii=False),
                        summary,
                        transcript_excerpt,
                        json.dumps(keyword_hits or [], ensure_ascii=False),
                        json.dumps(jev_results or {}, ensure_ascii=False),
                        json.dumps(acoustic_features or {}, ensure_ascii=False),
                        json.dumps(llm_review, ensure_ascii=False)
                        if llm_review is not None
                        else None,
                        start_sec,
                        end_sec,
                        evidence_path,
                        "pending",
                        None,
                        "",
                        webhook_url,
                        webhook_status,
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
                "SELECT * FROM monitor_alerts WHERE alert_id = ?", (aid,)
            ).fetchone()
            assert row is not None
            return _row_to_alert(row)

    def get_alert(self, alert_id: str) -> Optional[AlertRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM monitor_alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            return _row_to_alert(row) if row is not None else None

    def list_alerts(
        self,
        *,
        status: Optional[str] = None,
        risk_level: Optional[str] = None,
        source: Optional[str] = None,
        session_id: Optional[str] = None,
        tenant: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[AlertRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if risk_level:
            clauses.append("risk_level = ?")
            params.append(risk_level)
        if source:
            clauses.append("source = ?")
            params.append(source)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if tenant:
            clauses.append("tenant = ?")
            params.append(tenant)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM monitor_alerts {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                tuple(params),
            ).fetchall()
            return [_row_to_alert(r) for r in rows]

    def acknowledge_alert(
        self,
        alert_id: str,
        *,
        status: str = "acknowledged",
        operator: str = "",
        note: str = "",
    ) -> Optional[AlertRecord]:
        if status not in {"pending", "acknowledged", "resolved", "false_positive"}:
            raise ValueError(f"Unsupported alert status: {status}")
        now = time.time()
        with self._lock:
            existing = self.get_alert(alert_id)
            if existing is None:
                return None
            self._conn.execute(
                """
                UPDATE monitor_alerts
                SET status = ?, operator = ?, note = ?, updated_at = ?
                WHERE alert_id = ?
                """,
                (status, operator or existing.operator, note, now, alert_id),
            )
            return self.get_alert(alert_id)

    def update_webhook_status(self, alert_id: str, webhook_status: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE monitor_alerts SET webhook_status = ?, updated_at = ? WHERE alert_id = ?",
                (webhook_status, now, alert_id),
            )

    def count_alerts_by_status(self) -> dict[str, int]:
        counts = {
            "pending": 0,
            "acknowledged": 0,
            "resolved": 0,
            "false_positive": 0,
        }
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM monitor_alerts GROUP BY status"
            ).fetchall()
            for row in rows:
                counts[str(row["status"])] = int(row["cnt"])
        return counts

    def cleanup_alerts(
        self,
        *,
        retention_hours: float,
        max_alerts: int,
        now: Optional[float] = None,
    ) -> tuple[int, list[str]]:
        """Purge expired or over-cap alerts and return removed evidence paths."""
        current = now if now is not None else time.time()
        removed_ids: list[str] = []
        evidence_paths: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                if retention_hours > 0:
                    cutoff = current - retention_hours * 3600.0
                    rows = self._conn.execute(
                        "SELECT alert_id, evidence_path FROM monitor_alerts WHERE created_at < ?",
                        (cutoff,),
                    ).fetchall()
                    for r in rows:
                        removed_ids.append(r["alert_id"])
                        if r["evidence_path"]:
                            evidence_paths.append(r["evidence_path"])
                if removed_ids:
                    placeholders = ",".join("?" for _ in removed_ids)
                    self._conn.execute(
                        f"DELETE FROM monitor_alerts WHERE alert_id IN ({placeholders})",
                        removed_ids,
                    )

                if max_alerts > 0:
                    total_row = self._conn.execute(
                        "SELECT COUNT(*) AS cnt FROM monitor_alerts"
                    ).fetchone()
                    total = int(total_row["cnt"]) if total_row else 0
                    if total > max_alerts:
                        excess = total - max_alerts
                        rows = self._conn.execute(
                            "SELECT alert_id, evidence_path FROM monitor_alerts "
                            "ORDER BY created_at ASC LIMIT ?",
                            (excess,),
                        ).fetchall()
                        extra_ids = [r["alert_id"] for r in rows]
                        for r in rows:
                            if r["evidence_path"]:
                                evidence_paths.append(r["evidence_path"])
                        if extra_ids:
                            placeholders = ",".join("?" for _ in extra_ids)
                            self._conn.execute(
                                f"DELETE FROM monitor_alerts WHERE alert_id IN ({placeholders})",
                                extra_ids,
                            )
                            removed_ids.extend(extra_ids)
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
        return len(removed_ids), evidence_paths
