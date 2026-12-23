"""Voice library and dual-speaker dialogue voice extraction package."""

from .extractor import (
    RoleClassification,
    SoloClipCandidate,
    find_best_solo_interval,
    identify_dialogue_roles,
)
from .service import (
    VoiceService,
    get_voice_service,
    reset_voice_service_for_tests,
)
from .store import SQLiteVoiceStore, VoiceExtractionRecord, VoiceRecord

__all__ = [
    "RoleClassification",
    "SQLiteVoiceStore",
    "SoloClipCandidate",
    "VoiceExtractionRecord",
    "VoiceRecord",
    "VoiceService",
    "find_best_solo_interval",
    "get_voice_service",
    "identify_dialogue_roles",
    "reset_voice_service_for_tests",
]
