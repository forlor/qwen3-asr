"""Data models and SQLite row mappers for intelligent audio monitoring."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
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


def row_to_keyword(row: sqlite3.Row) -> KeywordRecord:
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


def row_to_alert(row: sqlite3.Row) -> AlertRecord:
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
