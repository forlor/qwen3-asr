"""Lightweight MonitorService façade composing KeywordDetector, AlertManager, and OfflineMonitorAnalyzer."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings
from app.core.exceptions import InvalidParameterException

from .alerts import AlertManager
from .analyzer import OfflineMonitorAnalyzer
from .keywords import KeywordDetector
from .models import AlertRecord
from .realtime_bridge import RealtimeMonitorBridge
from .store import SQLiteMonitorStore
from .webhook import AlertWebhookDispatcher

logger = logging.getLogger(__name__)


class MonitorService:
    """Facade coordinating lifecycle, keyword hot-reload, alerts, and realtime/offline monitors."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        storage_dir: Optional[str] = None,
        seed_defaults: Optional[bool] = None,
        webhook_dispatcher: Optional[AlertWebhookDispatcher] = None,
    ) -> None:
        self._db_path = db_path or settings.MONITOR_DB_PATH
        self._storage_dir = Path(storage_dir or settings.MONITOR_STORAGE_DIR)
        self._store = SQLiteMonitorStore(self._db_path)
        use_seed = (
            settings.MONITOR_SEED_DEFAULT_KEYWORDS
            if seed_defaults is None
            else bool(seed_defaults)
        )
        self._detector = KeywordDetector(self._store, seed_defaults=use_seed)
        self._dispatcher = (
            webhook_dispatcher
            if webhook_dispatcher is not None
            else AlertWebhookDispatcher(self._store)
        )
        self._alerts = AlertManager(self._store, self._dispatcher, self._storage_dir)
        self._analyzer = OfflineMonitorAnalyzer(self._detector, self._alerts)
        self._cleanup_task: Optional[asyncio.Task[None]] = None
        self._started = False

    @property
    def store(self) -> SQLiteMonitorStore:
        return self._store

    @property
    def detector(self) -> KeywordDetector:
        return self._detector

    @property
    def dispatcher(self) -> AlertWebhookDispatcher:
        return self._dispatcher

    @dispatcher.setter
    def dispatcher(self, value: AlertWebhookDispatcher) -> None:
        self._dispatcher = value
        self._alerts.set_dispatcher(value)

    async def start(self) -> None:
        if self._started:
            return
        await self._dispatcher.start()
        self._started = True
        self._cleanup_task = asyncio.create_task(
            self._cleanup_loop(), name="monitor-alert-cleanup"
        )
        logger.info(
            "MonitorService started: keywords=%d, db=%s",
            self._detector.keyword_count,
            self._db_path,
        )

    async def stop(self) -> None:
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
        await self._dispatcher.stop()
        self._started = False

    def close(self) -> None:
        self._store.close()

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(300)
                await asyncio.to_thread(self._alerts.cleanup_expired_alerts)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Monitor alert cleanup loop error: %s", exc)

    def cleanup_expired_alerts(self) -> int:
        return self._alerts.cleanup_expired_alerts()

    # ---- Keyword Management ----

    def list_keywords(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [r.to_public_dict() for r in self._store.keywords.list(**kwargs)]

    def upsert_keywords(
        self, items: list[dict[str, Any]], *, tenant: str = "default"
    ) -> list[dict[str, Any]]:
        valid_severities = {"low", "medium", "high", "critical"}
        valid_modes = {"exact", "pinyin", "both"}
        normalized: list[dict[str, Any]] = []
        for item in items:
            word = str(item.get("word") or "").strip()
            if not word:
                raise InvalidParameterException("Keyword 'word' must not be empty")
            severity = str(item.get("severity") or "high").strip().lower()
            if severity not in valid_severities:
                raise InvalidParameterException(f"Invalid severity {severity!r}")
            mode = str(item.get("match_mode") or "both").strip().lower()
            if mode not in valid_modes:
                raise InvalidParameterException(f"Invalid match_mode {mode!r}")
            normalized.append(
                {
                    "word": word,
                    "category": str(item.get("category") or "custom").strip() or "custom",
                    "severity": severity,
                    "match_mode": mode,
                    "enabled": bool(item.get("enabled", True)),
                    "tenant": str(item.get("tenant") or tenant),
                    "description": str(item.get("description") or "").strip(),
                }
            )
        records = self._store.keywords.bulk_upsert(normalized, default_tenant=tenant)
        self._detector.reload()
        return [r.to_public_dict() for r in records]

    def delete_keyword(self, keyword_id: str) -> Optional[dict[str, Any]]:
        deleted = self._store.keywords.delete(keyword_id)
        if deleted is None:
            return None
        self._detector.reload()
        return deleted.to_public_dict()

    def scan_text(
        self,
        text: str,
        *,
        categories: Optional[set[str]] = None,
        enable_pinyin: bool = True,
    ) -> list[dict[str, Any]]:
        return self._detector.scan(text, categories=categories, enable_pinyin=enable_pinyin)

    # ---- Alerts & Analysis Delegation ----

    def record_alert(self, **kwargs: Any) -> dict[str, Any]:
        return self._alerts.record_alert(**kwargs)

    async def record_alert_async(self, **kwargs: Any) -> dict[str, Any]:
        return await self._alerts.record_alert_async(**kwargs)

    def list_alerts(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self._alerts.list_alerts(**kwargs)

    def get_alert(self, alert_id: str) -> Optional[AlertRecord]:
        return self._alerts.get_alert(alert_id)

    def acknowledge_alert(
        self, alert_id: str, *, status: str = "acknowledged", operator: str = "", note: str = ""
    ) -> Optional[dict[str, Any]]:
        return self._alerts.acknowledge_alert(alert_id, status=status, operator=operator, note=note)

    def status_summary(self) -> dict[str, Any]:
        counts = self._alerts.counts_by_status()
        return {
            "keywords_count": self._detector.keyword_count,
            "pending_alerts": counts.get("pending", 0),
            "alerts_by_status": counts,
        }

    def create_realtime_bridge(self, **kwargs: Any) -> RealtimeMonitorBridge:
        return RealtimeMonitorBridge(monitor_service=self, **kwargs)

    async def analyze_audio(self, audio_path: Optional[str], **kwargs: Any) -> dict[str, Any]:
        return await self._analyzer.analyze_audio(audio_path, **kwargs)


_monitor_service: Optional[MonitorService] = None


def get_monitor_service() -> MonitorService:
    global _monitor_service
    if _monitor_service is None:
        _monitor_service = MonitorService()
    return _monitor_service


def reset_monitor_service_for_tests(service: Optional[MonitorService] = None) -> None:
    global _monitor_service
    if _monitor_service is not None and _monitor_service is not service:
        try:
            _monitor_service.close()
        except Exception:
            pass
    _monitor_service = service
