"""SQLite WAL storage split into focused KeywordStore and AlertStore DAOs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .models import AlertRecord, KeywordRecord, row_to_alert, row_to_keyword

__all__ = ["AlertRecord", "AlertStore", "KeywordRecord", "KeywordStore", "SQLiteMonitorStore"]


class KeywordStore:
    """Thread-safe SQLite DAO for sensitive keyword rules."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    def count(self, *, enabled_only: bool = True) -> int:
        sql = (
            "SELECT COUNT(*) AS cnt FROM monitor_keywords WHERE enabled = 1"
            if enabled_only
            else "SELECT COUNT(*) AS cnt FROM monitor_keywords"
        )
        with self._lock:
            row = self._conn.execute(sql).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def bulk_upsert(
        self, items: list[dict[str, Any]], *, default_tenant: str = "default"
    ) -> list[KeywordRecord]:
        now = time.time()
        kids: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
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
                            "UPDATE monitor_keywords SET category=?, severity=?, match_mode=?, "
                            "enabled=?, description=?, updated_at=? WHERE keyword_id=?",
                            (category, severity, match_mode, enabled, description, now, kid),
                        )
                    else:
                        kid = str(item.get("keyword_id") or f"kw_{uuid.uuid4().hex[:12]}")
                        self._conn.execute(
                            "INSERT INTO monitor_keywords (keyword_id, word, category, severity, "
                            "match_mode, enabled, tenant, description, created_at, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (kid, word, category, severity, match_mode, enabled, tenant, description, now, now),
                        )
                    kids.append(kid)
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            rows = [
                self._conn.execute("SELECT * FROM monitor_keywords WHERE keyword_id = ?", (kid,)).fetchone()
                for kid in kids
            ]
            return [row_to_keyword(r) for r in rows if r is not None]

    def seed_missing(
        self, items: list[dict[str, Any]], *, default_tenant: str = "default"
    ) -> int:
        """Idempotently insert missing default keywords without overwriting existing rules."""
        now = time.time()
        inserted = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                for item in items:
                    word = str(item.get("word", "")).strip()
                    if not word:
                        continue
                    tenant = str(item.get("tenant") or default_tenant)
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO monitor_keywords (keyword_id, word, category, severity, "
                        "match_mode, enabled, tenant, description, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            str(item.get("keyword_id") or f"kw_{uuid.uuid4().hex[:12]}"),
                            word,
                            str(item.get("category") or "general"),
                            str(item.get("severity") or "high"),
                            str(item.get("match_mode") or "both"),
                            1 if item.get("enabled", True) else 0,
                            tenant,
                            str(item.get("description") or ""),
                            now,
                            now,
                        ),
                    )
                    inserted += int(cur.rowcount or 0)
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
        return inserted

    def upsert(self, **kwargs: Any) -> KeywordRecord:
        word = str(kwargs.get("word", "")).strip()
        if not word:
            raise ValueError("Keyword word cannot be empty")
        saved = self.bulk_upsert([kwargs], default_tenant=str(kwargs.get("tenant") or "default"))
        return saved[0]

    def get(self, keyword_id: str) -> Optional[KeywordRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM monitor_keywords WHERE keyword_id = ?", (keyword_id,)
            ).fetchone()
            return row_to_keyword(row) if row is not None else None

    def list(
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
            return [row_to_keyword(r) for r in rows]

    def delete(self, keyword_id: str) -> Optional[KeywordRecord]:
        with self._lock:
            rec = self.get(keyword_id)
            if rec is None:
                return None
            self._conn.execute("DELETE FROM monitor_keywords WHERE keyword_id = ?", (keyword_id,))
            return rec


class AlertStore:
    """Thread-safe SQLite DAO for triggered risk alerts and retention cleanup."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    def create(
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
                    "INSERT INTO monitor_alerts (alert_id, source, session_id, job_id, tenant, "
                    "risk_level, risk_score, categories_json, summary, transcript_excerpt, "
                    "keyword_hits_json, jev_results_json, acoustic_features_json, llm_review_json, "
                    "start_sec, end_sec, evidence_path, status, operator, note, webhook_url, "
                    "webhook_status, metadata_json, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        aid, source, session_id, job_id, tenant, risk_level, float(risk_score),
                        json.dumps(categories, ensure_ascii=False), summary, transcript_excerpt,
                        json.dumps(keyword_hits or [], ensure_ascii=False),
                        json.dumps(jev_results or {}, ensure_ascii=False),
                        json.dumps(acoustic_features or {}, ensure_ascii=False),
                        json.dumps(llm_review, ensure_ascii=False) if llm_review is not None else None,
                        start_sec, end_sec, evidence_path, "pending", None, "",
                        webhook_url, webhook_status,
                        json.dumps(metadata or {}, ensure_ascii=False), now, now,
                    ),
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
            row = self._conn.execute("SELECT * FROM monitor_alerts WHERE alert_id = ?", (aid,)).fetchone()
            assert row is not None
            return row_to_alert(row)

    def get(self, alert_id: str) -> Optional[AlertRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM monitor_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return row_to_alert(row) if row is not None else None

    def list(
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
        clauses, params = [], []
        for col, val in (
            ("status", status), ("risk_level", risk_level),
            ("source", source), ("session_id", session_id), ("tenant", tenant),
        ):
            if val:
                clauses.append(f"{col} = ?")
                params.append(val)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM monitor_alerts {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                tuple(params),
            ).fetchall()
            return [row_to_alert(r) for r in rows]

    def acknowledge(
        self, alert_id: str, *, status: str = "acknowledged", operator: str = "", note: str = ""
    ) -> Optional[AlertRecord]:
        if status not in {"pending", "acknowledged", "resolved", "false_positive"}:
            raise ValueError(f"Unsupported alert status: {status}")
        now = time.time()
        with self._lock:
            existing = self.get(alert_id)
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE monitor_alerts SET status=?, operator=?, note=?, updated_at=? WHERE alert_id=?",
                (status, operator or existing.operator, note, now, alert_id),
            )
            return self.get(alert_id)

    def update_webhook_status(self, alert_id: str, webhook_status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE monitor_alerts SET webhook_status=?, updated_at=? WHERE alert_id=?",
                (webhook_status, time.time(), alert_id),
            )

    def count_by_status(self) -> dict[str, int]:
        counts = {"pending": 0, "acknowledged": 0, "resolved": 0, "false_positive": 0}
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM monitor_alerts GROUP BY status"
            ).fetchall()
            for row in rows:
                counts[str(row["status"])] = int(row["cnt"])
        return counts

    def cleanup(
        self, *, retention_hours: float, max_alerts: int, now: Optional[float] = None
    ) -> tuple[int, list[str]]:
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
                    self._delete_rows(rows, removed_ids, evidence_paths)
                if max_alerts > 0:
                    total_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM monitor_alerts").fetchone()
                    excess = (int(total_row["cnt"]) if total_row else 0) - max_alerts
                    if excess > 0:
                        rows = self._conn.execute(
                            "SELECT alert_id, evidence_path FROM monitor_alerts ORDER BY created_at ASC LIMIT ?",
                            (excess,),
                        ).fetchall()
                        self._delete_rows(rows, removed_ids, evidence_paths)
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise
        return len(removed_ids), evidence_paths

    def _delete_rows(
        self, rows: list[sqlite3.Row], removed_ids: list[str], evidence_paths: list[str]
    ) -> None:
        ids = [r["alert_id"] for r in rows]
        for r in rows:
            if r["evidence_path"]:
                evidence_paths.append(r["evidence_path"])
        if ids:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(f"DELETE FROM monitor_alerts WHERE alert_id IN ({placeholders})", ids)
            removed_ids.extend(ids)


class SQLiteMonitorStore:
    """Thin WAL SQLite connection façade exposing KeywordStore and AlertStore."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.keywords = KeywordStore(self._conn, self._lock)
        self.alerts = AlertStore(self._conn, self._lock)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS monitor_keywords ("
                "keyword_id TEXT PRIMARY KEY, word TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'general', "
                "severity TEXT NOT NULL DEFAULT 'high', match_mode TEXT NOT NULL DEFAULT 'both', "
                "enabled INTEGER NOT NULL DEFAULT 1, tenant TEXT NOT NULL DEFAULT 'default', "
                "description TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL, "
                "UNIQUE(word, tenant));"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_monitor_kw_cat ON monitor_keywords(category, enabled);")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS monitor_alerts ("
                "alert_id TEXT PRIMARY KEY, source TEXT NOT NULL DEFAULT 'offline', session_id TEXT, job_id TEXT, "
                "tenant TEXT NOT NULL DEFAULT 'default', risk_level TEXT NOT NULL, risk_score REAL NOT NULL DEFAULT 0.0, "
                "categories_json TEXT NOT NULL DEFAULT '[]', summary TEXT NOT NULL DEFAULT '', "
                "transcript_excerpt TEXT NOT NULL DEFAULT '', keyword_hits_json TEXT NOT NULL DEFAULT '[]', "
                "jev_results_json TEXT NOT NULL DEFAULT '{}', acoustic_features_json TEXT NOT NULL DEFAULT '{}', "
                "llm_review_json TEXT, start_sec REAL, end_sec REAL, evidence_path TEXT, "
                "status TEXT NOT NULL DEFAULT 'pending', operator TEXT, note TEXT NOT NULL DEFAULT '', "
                "webhook_url TEXT, webhook_status TEXT NOT NULL DEFAULT 'none', "
                "metadata_json TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL, updated_at REAL NOT NULL);"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_monitor_alerts_status_created ON monitor_alerts(status, created_at DESC);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_monitor_alerts_level_created ON monitor_alerts(risk_level, created_at DESC);")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    # Backward-compatible delegation methods
    def count_keywords(self, *, enabled_only: bool = True) -> int:
        return self.keywords.count(enabled_only=enabled_only)

    def upsert_keyword(self, **kwargs: Any) -> KeywordRecord:
        return self.keywords.upsert(**kwargs)

    def bulk_upsert_keywords(self, items: list[dict[str, Any]], *, default_tenant: str = "default") -> list[KeywordRecord]:
        return self.keywords.bulk_upsert(items, default_tenant=default_tenant)

    def seed_missing_keywords(self, items: list[dict[str, Any]], *, default_tenant: str = "default") -> int:
        return self.keywords.seed_missing(items, default_tenant=default_tenant)

    def get_keyword(self, keyword_id: str) -> Optional[KeywordRecord]:
        return self.keywords.get(keyword_id)

    def list_keywords(self, **kwargs: Any) -> list[KeywordRecord]:
        return self.keywords.list(**kwargs)

    def delete_keyword(self, keyword_id: str) -> Optional[KeywordRecord]:
        return self.keywords.delete(keyword_id)

    def create_alert(self, **kwargs: Any) -> AlertRecord:
        return self.alerts.create(**kwargs)

    def get_alert(self, alert_id: str) -> Optional[AlertRecord]:
        return self.alerts.get(alert_id)

    def list_alerts(self, **kwargs: Any) -> list[AlertRecord]:
        return self.alerts.list(**kwargs)

    def acknowledge_alert(self, alert_id: str, **kwargs: Any) -> Optional[AlertRecord]:
        return self.alerts.acknowledge(alert_id, **kwargs)

    def update_webhook_status(self, alert_id: str, webhook_status: str) -> None:
        self.alerts.update_webhook_status(alert_id, webhook_status)

    def count_alerts_by_status(self) -> dict[str, int]:
        return self.alerts.count_by_status()

    def cleanup_alerts(self, **kwargs: Any) -> tuple[int, list[str]]:
        return self.alerts.cleanup(**kwargs)
