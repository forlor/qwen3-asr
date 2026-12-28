"""Intelligent Audio Monitoring & Risk Assessment subsystem."""

from .acoustic import extract_acoustic_features
from .fusion import (
    RISK_ORDER,
    evaluate_risk,
    review_with_llm,
    risk_level_meets_threshold,
)
from .keywords import DEFAULT_SEED_KEYWORDS, KeywordDetector
from .realtime_bridge import RealtimeMonitorBridge
from .service import (
    MonitorService,
    get_monitor_service,
    reset_monitor_service_for_tests,
)
from .store import AlertRecord, KeywordRecord, SQLiteMonitorStore
from .webhook import AlertWebhookDispatcher, compute_webhook_signature

__all__ = [
    "AlertRecord",
    "AlertWebhookDispatcher",
    "DEFAULT_SEED_KEYWORDS",
    "KeywordDetector",
    "KeywordRecord",
    "MonitorService",
    "RISK_ORDER",
    "RealtimeMonitorBridge",
    "SQLiteMonitorStore",
    "compute_webhook_signature",
    "evaluate_risk",
    "extract_acoustic_features",
    "get_monitor_service",
    "reset_monitor_service_for_tests",
    "review_with_llm",
    "risk_level_meets_threshold",
]
