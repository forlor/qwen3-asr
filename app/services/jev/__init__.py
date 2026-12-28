"""Qwen-Audio-3.1-Jev audio evaluation microservice and client.

Client/service imports are lazy (PEP 562) so the isolated /opt/venv-jev inference
server can import ``app.services.jev.server`` without requiring ``httpx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .presets import (
    DEFAULT_MONITOR_PRESETS,
    DEFAULT_REALTIME_PRESETS,
    JEV_PRESETS,
    JevTaskSpec,
    get_preset_tasks,
    list_presets,
)

if TYPE_CHECKING:
    from .client import JevClient
    from .service import JevService, get_jev_service, reset_jev_service_for_tests

__all__ = [
    "DEFAULT_MONITOR_PRESETS",
    "DEFAULT_REALTIME_PRESETS",
    "JEV_PRESETS",
    "JevClient",
    "JevService",
    "JevTaskSpec",
    "get_jev_service",
    "get_preset_tasks",
    "list_presets",
    "reset_jev_service_for_tests",
]


def __getattr__(name: str) -> Any:
    if name == "JevClient":
        from .client import JevClient

        return JevClient
    if name in {"JevService", "get_jev_service", "reset_jev_service_for_tests"}:
        from . import service as _svc

        return getattr(_svc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
