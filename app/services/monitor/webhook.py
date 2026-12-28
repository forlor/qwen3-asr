"""Async non-blocking HMAC-signed webhook dispatcher for monitoring risk alerts."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Callable, Optional

import httpx

from app.core.config import settings
from app.core.metrics import get_metrics

from .store import SQLiteMonitorStore

logger = logging.getLogger(__name__)


def compute_webhook_signature(body_bytes: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class AlertWebhookDispatcher:
    """Bounded async queue + background workers for alert webhook delivery with retry."""

    def __init__(
        self,
        store: SQLiteMonitorStore,
        *,
        worker_count: int = 2,
        max_queue_size: int = 1000,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        self._store = store
        self._worker_count = max(1, worker_count)
        self._max_queue_size = max(10, max_queue_size)
        self._max_retries = max(1, max_retries)
        self._retry_base_delay = max(0.01, retry_base_delay)
        self._http_client_factory = http_client_factory
        self._queue: Optional[asyncio.Queue[tuple[str, str, dict[str, Any]]]] = None
        self._workers: list[asyncio.Task[None]] = []
        self._client: Optional[httpx.AsyncClient] = None
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._queue = asyncio.Queue(maxsize=self._max_queue_size)
        self._client = (
            self._http_client_factory()
            if self._http_client_factory is not None
            else httpx.AsyncClient(
                timeout=settings.MONITOR_WEBHOOK_TIMEOUT_SECONDS,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        )
        self._started = True
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"monitor-webhook-{idx}")
            for idx in range(self._worker_count)
        ]

    async def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        for task in self._workers:
            task.cancel()
        for task in self._workers:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._workers.clear()
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._queue = None

    def enqueue(self, alert_dict: dict[str, Any], webhook_url: Optional[str]) -> bool:
        target = (webhook_url or settings.MONITOR_WEBHOOK_URL or "").strip()
        if not target:
            return False
        if not self._started or self._queue is None:
            logger.debug("Monitor webhook dispatcher not running; skipping alert %s", alert_dict.get("alert_id"))
            return False
        alert_id = str(alert_dict.get("alert_id") or "")
        payload = {
            "event": "monitor.alert.triggered",
            "timestamp": time.time(),
            "alert": alert_dict,
        }
        try:
            self._queue.put_nowait((alert_id, target, payload))
            return True
        except asyncio.QueueFull:
            logger.warning("Monitor webhook queue full; dropping webhook for alert %s", alert_id)
            if alert_id:
                self._store.update_webhook_status(alert_id, "failed")
            get_metrics().record_monitor_webhook(delivered=False)
            return False

    async def flush(self, timeout: float = 5.0) -> None:
        if self._queue is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def _deliver_one(
        self, alert_id: str, url: str, payload: dict[str, Any]
    ) -> None:
        assert self._client is not None
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-AsrServe-Event": "monitor.alert.triggered",
        }
        secret = (settings.MONITOR_WEBHOOK_SECRET or "").strip()
        if secret:
            headers["X-AsrServe-Signature"] = compute_webhook_signature(body, secret)

        delivered = False
        for attempt in range(self._max_retries):
            try:
                resp = await self._client.post(
                    url,
                    content=body,
                    headers=headers,
                    timeout=settings.MONITOR_WEBHOOK_TIMEOUT_SECONDS,
                )
                if 200 <= resp.status_code < 300:
                    delivered = True
                    break
                logger.warning(
                    "Monitor webhook alert=%s attempt=%d/%d HTTP %d",
                    alert_id,
                    attempt + 1,
                    self._max_retries,
                    resp.status_code,
                )
            except Exception as exc:
                logger.warning(
                    "Monitor webhook alert=%s attempt=%d/%d error: %s",
                    alert_id,
                    attempt + 1,
                    self._max_retries,
                    exc,
                )
            if attempt + 1 < self._max_retries:
                await asyncio.sleep(self._retry_base_delay * (2**attempt))

        if alert_id:
            self._store.update_webhook_status(
                alert_id, "delivered" if delivered else "failed"
            )
        get_metrics().record_monitor_webhook(delivered=delivered)

    async def _worker_loop(self, worker_id: int) -> None:
        assert self._queue is not None
        while True:
            alert_id, url, payload = await self._queue.get()
            try:
                await self._deliver_one(alert_id, url, payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Monitor webhook worker %d unexpected error: %s", worker_id, exc)
            finally:
                self._queue.task_done()
