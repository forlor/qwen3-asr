"""Fun-CosyVoice3-0.5B-2512 TTS service package."""

from .client import TTSClient
from .prosody import annotate_inline_prosody, balance_strong_tags_across_chunks
from .realtime_bridge import RealtimeTTSBridge
from .service import (
    TTSService,
    get_tts_service,
    pcm16_to_mp3_bytes,
    pcm16_to_wav_bytes,
    reset_tts_service_for_tests,
    split_tts_sentences,
    wav_streaming_header,
)

__all__ = [
    "RealtimeTTSBridge",
    "TTSClient",
    "TTSService",
    "annotate_inline_prosody",
    "balance_strong_tags_across_chunks",
    "get_tts_service",
    "pcm16_to_mp3_bytes",
    "pcm16_to_wav_bytes",
    "reset_tts_service_for_tests",
    "split_tts_sentences",
    "wav_streaming_header",
]
