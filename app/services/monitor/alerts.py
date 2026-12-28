"""Alert persistence, WAV evidence retention, disposition, and async non-blocking recording."""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
import wave
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings
from app.core.exceptions import InvalidParameterException
from app.core.metrics import get_metrics

from .models import AlertRecord
from .store import SQLiteMonitorStore
from .webhook import AlertWebhookDispatcher

logger = logging.getLogger(__name__)


def _write_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


class AlertManager:
    """Manages alert persistence, evidence WAV files, webhook dispatch, and retention cleanup."""

    def __init__(
        self,
        store: SQLiteMonitorStore,
        dispatcher: AlertWebhookDispatcher,
        storage_dir: Path,
    ) -> None:
        self._store = store
        self._dispatcher = dispatcher
        self._storage_dir = storage_dir
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    @property
    def dispatcher(self) -> AlertWebhookDispatcher:
        return self._dispatcher

    def set_dispatcher(self, dispatcher: AlertWebhookDispatcher) -> None:
        self._dispatcher = dispatcher

    def _persist_sync(
        self,
        *,
        source: str,
        assessment: dict[str, Any],
        transcript_excerpt: str,
        keyword_hits: Optional[list[dict[str, Any]]],
        jev_results: Optional[dict[str, Any]],
        acoustic_features: Optional[dict[str, Any]],
        llm_review: Optional[dict[str, Any]],
        start_sec: Optional[float],
        end_sec: Optional[float],
        evidence_pcm: Optional[bytes],
        evidence_sample_rate: int,
        session_id: Optional[str],
        job_id: Optional[str],
        tenant: str,
        webhook_url: Optional[str],
        metadata: Optional[dict[str, Any]],
    ) -> tuple[dict[str, Any], Optional[str]]:
        alert_id = f"alert_{uuid.uuid4().hex[:16]}"
        evidence_path: Optional[str] = None
        if evidence_pcm:
            target = self._storage_dir / f"{alert_id}.wav"
            try:
                _write_pcm16_wav(target, evidence_pcm, evidence_sample_rate)
                evidence_path = str(target)
            except Exception as exc:
                logger.warning("Failed to save alert evidence WAV %s: %s", target, exc)

        resolved_webhook = (webhook_url or settings.MONITOR_WEBHOOK_URL or "").strip() or None
        record = self._store.alerts.create(
            alert_id=alert_id,
            source=source,
            session_id=session_id,
            job_id=job_id,
            tenant=tenant,
            risk_level=str(assessment["risk_level"]),
            risk_score=float(assessment["risk_score"]),
            categories=list(assessment.get("categories") or []),
            summary=str(assessment.get("summary") or ""),
            transcript_excerpt=transcript_excerpt[:1000],
            keyword_hits=keyword_hits or [],
            jev_results=jev_results or {},
            acoustic_features=acoustic_features or {},
            llm_review=llm_review,
            start_sec=start_sec,
            end_sec=end_sec,
            evidence_path=evidence_path,
            webhook_url=resolved_webhook,
            webhook_status="pending" if resolved_webhook else "none",
            metadata=metadata,
        )
        get_metrics().inc_monitor_alert()
        return record.to_public_dict(), resolved_webhook

    def record_alert(self, **kwargs: Any) -> dict[str, Any]:
        """Synchronous alert persistence + webhook enqueue (for non-async callers/tests)."""
        defaults = {
            "transcript_excerpt": "",
            "keyword_hits": None,
            "jev_results": None,
            "acoustic_features": None,
            "llm_review": None,
            "start_sec": None,
            "end_sec": None,
            "evidence_pcm": None,
            "evidence_sample_rate": 16000,
            "session_id": None,
            "job_id": None,
            "tenant": "default",
            "webhook_url": None,
            "metadata": None,
        }
        defaults.update(kwargs)
        public, resolved_webhook = self._persist_sync(**defaults)
        if resolved_webhook:
            self._dispatcher.enqueue(public, resolved_webhook)
        return public

    async def record_alert_async(self, **kwargs: Any) -> dict[str, Any]:
        """Non-blocking alert persistence: offloads WAV & SQLite I/O to a worker thread."""
        defaults = {
            "transcript_excerpt": "",
            "keyword_hits": None,
            "jev_results": None,
            "acoustic_features": None,
            "llm_review": None,
            "start_sec": None,
            "end_sec": None,
            "evidence_pcm": None,
            "evidence_sample_rate": 16000,
            "session_id": None,
            "job_id": None,
            "tenant": "default",
            "webhook_url": None,
            "metadata": None,
        }
        defaults.update(kwargs)
        public, resolved_webhook = await asyncio.to_thread(self._persist_sync, **defaults)
        if resolved_webhook:
            self._dispatcher.enqueue(public, resolved_webhook)
        return public

    def list_alerts(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [r.to_public_dict() for r in self._store.alerts.list(**kwargs)]

    def get_alert(self, alert_id: str) -> Optional[AlertRecord]:
        return self._store.alerts.get(alert_id)

    def acknowledge_alert(
        self, alert_id: str, *, status: str = "acknowledged", operator: str = "", note: str = ""
    ) -> Optional[dict[str, Any]]:
        try:
            updated = self._store.alerts.acknowledge(
                alert_id, status=status, operator=operator, note=note
            )
        except ValueError as exc:
            raise InvalidParameterException(str(exc)) from exc
        return updated.to_public_dict() if updated is not None else None

    def cleanup_expired_alerts(self) -> int:
        count, evidence_paths = self._store.alerts.cleanup(
            retention_hours=settings.MONITOR_ALERT_RETENTION_HOURS,
            max_alerts=settings.MONITOR_MAX_ALERTS,
        )
        for path in evidence_paths:
            try:
                if path and os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        return count

    def counts_by_status(self) -> dict[str, int]:
        return self._store.alerts.count_by_status()
