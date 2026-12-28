# -*- coding: utf-8 -*-
"""Shared capability-to-model asset definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from app.core.config import settings
from app.services.realtime.protocol import MODEL_REPOSITORY, MODEL_REVISION
from .punctuation import MODEL_HASHES, MODEL_ID, MODEL_REVISION as PUNCTUATION_REVISION

TTS_MODEL_ID = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
JEV_MODEL_ID = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"


@dataclass(frozen=True)
class ModelAsset:
    model_id: str
    description: str
    revision: Optional[str] = None
    required_patterns: tuple[str, ...] = ()
    alternative_required_patterns: tuple[tuple[str, ...], ...] = ()
    min_total_size_bytes: int = 0
    local_dir: str | None = None
    hub: str = "huggingface"
    file_hashes: tuple[tuple[str, str], ...] = ()
    download_all: bool = False


def get_huggingface_assets() -> list[ModelAsset]:
    """Return the diarizer, shared ASR checkpoint, and timestamp aligner."""
    assets = [
        ModelAsset(
            model_id="nvidia/Nemotron-3-Diarization",
            revision="f667ed73aee57d40cc39428eb768b4fd87a0a29e",
            description="Nemotron Speaker Diarization",
            required_patterns=(
                "config.json",
                "processor_config.json",
                "model.safetensors",
            ),
            min_total_size_bytes=100_000_000,
            local_dir=settings.NEMOTRON_MODEL_PATH,
        ),
        ModelAsset(
            model_id=MODEL_REPOSITORY,
            description="Confucius4-R2T2",
            revision=MODEL_REVISION,
            required_patterns=(
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
            alternative_required_patterns=(
                ("model.safetensors",),
                ("model.safetensors.index.json", "model-*.safetensors"),
            ),
            min_total_size_bytes=500_000_000,
        ),
        ModelAsset(
            model_id="Qwen/Qwen3-ForcedAligner-0.6B",
            description="Forced Aligner",
            required_patterns=("config.json", "model.safetensors"),
            min_total_size_bytes=500_000_000,
        ),
    ]

    return assets if settings.ALIGNMENT_MODE == "forced" else assets[:-1]

def get_tts_model_asset() -> ModelAsset:
    """Return the optional Fun-CosyVoice3-0.5B-2512 model asset."""
    return ModelAsset(
        model_id=TTS_MODEL_ID,
        description="Fun-CosyVoice3-0.5B-2512 TTS",
        required_patterns=(
            "cosyvoice3.yaml",
            "llm.pt",
            "flow.pt",
            "hift.pt",
            "campplus.onnx",
            "speech_tokenizer_v3.onnx",
        ),
        min_total_size_bytes=500_000_000,
        local_dir=settings.TTS_MODEL_PATH,
        hub="modelscope",
        download_all=True,
    )


def _is_tts_enabled() -> bool:
    if settings.ENABLE_TTS:
        return True
    return os.getenv("ENABLE_TTS", "").strip().lower() in {"1", "true", "yes", "on"}


def get_jev_model_asset() -> ModelAsset:
    """Return the optional FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny model asset."""
    return ModelAsset(
        model_id=JEV_MODEL_ID,
        description="Qwen-Audio-3.1-Jev-Tiny",
        required_patterns=(
            "config.json",
            "mel_filters.npz",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
        alternative_required_patterns=(
            ("model.safetensors",),
            ("model.safetensors.index.json", "*.safetensors"),
        ),
        min_total_size_bytes=500_000_000,
        local_dir=settings.JEV_MODEL_PATH,
        hub="modelscope",
        download_all=True,
    )


def _is_jev_enabled() -> bool:
    if settings.ENABLE_JEV:
        return True
    return os.getenv("ENABLE_JEV", "").strip().lower() in {"1", "true", "yes", "on"}


def get_model_assets() -> list[ModelAsset]:
    assets = [
        *get_huggingface_assets(),
        ModelAsset(
            model_id=MODEL_ID,
            description="CT-Transformer Punctuation",
            revision=PUNCTUATION_REVISION,
            required_patterns=("config.yaml", "model.pt", "tokens.json"),
            min_total_size_bytes=290_000_000,
            local_dir=settings.PUNCTUATION_MODEL_PATH,
            hub="modelscope",
            file_hashes=MODEL_HASHES,
        ),
    ]
    if _is_tts_enabled():
        assets.append(get_tts_model_asset())
    if _is_jev_enabled():
        assets.append(get_jev_model_asset())
    return assets
