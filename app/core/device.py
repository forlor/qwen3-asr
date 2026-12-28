"""Select an explicit CPU or CUDA device without runtime fallback."""

import logging
import os

import torch

logger = logging.getLogger(__name__)
_GIB = 1024**3


def detect_device(configured: str = "cuda:0") -> str:
    if configured == "cpu":
        return "cpu"
    if configured != "cuda:0":
        raise ValueError(
            "DEVICE must be cpu or cuda:0; select the GPU with CUDA_VISIBLE_DEVICES"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda:0 requires an available NVIDIA CUDA GPU")
    return "cuda:0"


def get_cuda_total_vram_bytes(device_index: int = 0) -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(device_index).total_memory)


def scale_vram_utilization(
    requested_fraction: float,
    *,
    budget_gb: float,
    total_vram_bytes: int,
) -> float:
    """Scale a GPU memory fraction when simulating a smaller GPU (e.g. 24G on a 48G L20)."""
    if budget_gb <= 0 or total_vram_bytes <= 0:
        return requested_fraction
    budget_bytes = budget_gb * _GIB
    if budget_bytes >= total_vram_bytes:
        return requested_fraction
    scaled = requested_fraction * (budget_bytes / total_vram_bytes)
    return round(max(0.05, min(0.95, scaled)), 4)


def compute_effective_vram_utilization(
    requested_fraction: float,
    *,
    budget_gb: float | None = None,
    device_index: int = 0,
) -> float:
    """Compute effective vLLM gpu_memory_utilization under optional GPU_VRAM_BUDGET_GB."""
    from .config import settings

    effective_budget = (
        budget_gb if budget_gb is not None else settings.GPU_VRAM_BUDGET_GB
    )
    if effective_budget <= 0:
        return requested_fraction
    total_bytes = get_cuda_total_vram_bytes(device_index)
    scaled = scale_vram_utilization(
        requested_fraction,
        budget_gb=effective_budget,
        total_vram_bytes=total_bytes,
    )
    if scaled != requested_fraction:
        logger.info(
            "Scaled vLLM gpu_memory_utilization %.4f -> %.4f for GPU_VRAM_BUDGET_GB=%.1f (physical=%.1fGB)",
            requested_fraction,
            scaled,
            effective_budget,
            total_bytes / _GIB,
        )
    return scaled


def apply_pytorch_vram_budget(
    device: str,
    *,
    budget_gb: float | None = None,
    device_index: int = 0,
) -> float | None:
    """Cap PyTorch API-process VRAM so Nemotron respects GPU_VRAM_BUDGET_GB on larger GPUs."""
    from .config import settings

    if device == "cpu" or not torch.cuda.is_available():
        return None
    effective_budget = (
        budget_gb if budget_gb is not None else settings.GPU_VRAM_BUDGET_GB
    )
    if effective_budget <= 0:
        return None
    total_bytes = get_cuda_total_vram_bytes(device_index)
    total_gb = total_bytes / _GIB if total_bytes > 0 else 0.0
    if total_gb <= 0 or effective_budget >= total_gb:
        return None

    r2t2_util = float(os.getenv("R2T2_GPU_MEMORY_UTILIZATION", "0.30"))
    aligner_util = (
        float(os.getenv("FORCED_ALIGNER_GPU_MEMORY_UTILIZATION", "0.15"))
        if settings.ALIGNMENT_MODE == "forced"
        else 0.0
    )
    tts_util = settings.TTS_GPU_MEMORY_FRACTION if settings.ENABLE_TTS else 0.0
    jev_util = settings.JEV_GPU_MEMORY_FRACTION if settings.ENABLE_JEV else 0.0
    reserved_by_others_gb = effective_budget * (
        r2t2_util + aligner_util + tts_util + jev_util
    )
    remaining_gb = max(1.0, effective_budget - reserved_by_others_gb)
    fraction = round(min(1.0, remaining_gb / total_gb), 4)
    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    logger.info(
        "Applied PyTorch per-process VRAM cap: %.4f (%.1fGB of %.1fGB) for GPU_VRAM_BUDGET_GB=%.1f",
        fraction,
        remaining_gb,
        total_gb,
        effective_budget,
    )
    return fraction


def apply_tts_vram_budget(
    device: str,
    *,
    budget_gb: float | None = None,
    tts_fraction: float | None = None,
    device_index: int = 0,
) -> float | None:
    """Cap TTS PyTorch sub-process VRAM under GPU_VRAM_BUDGET_GB."""
    from .config import settings

    if device == "cpu" or not torch.cuda.is_available():
        return None
    effective_budget = (
        budget_gb if budget_gb is not None else settings.GPU_VRAM_BUDGET_GB
    )
    if effective_budget <= 0:
        return None
    total_bytes = get_cuda_total_vram_bytes(device_index)
    total_gb = total_bytes / _GIB if total_bytes > 0 else 0.0
    if total_gb <= 0:
        return None
    requested_fraction = (
        tts_fraction if tts_fraction is not None else settings.TTS_GPU_MEMORY_FRACTION
    )
    target_gb = min(total_gb, effective_budget * requested_fraction)
    fraction = round(max(0.05, min(1.0, target_gb / total_gb)), 4)
    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    logger.info(
        "Applied TTS process VRAM cap: %.4f (%.1fGB of %.1fGB) for GPU_VRAM_BUDGET_GB=%.1f",
        fraction,
        target_gb,
        total_gb,
        effective_budget,
    )
    return fraction


def apply_jev_vram_budget(
    device: str,
    *,
    budget_gb: float | None = None,
    jev_fraction: float | None = None,
    device_index: int = 0,
) -> float | None:
    """Cap Jev PyTorch sub-process VRAM under GPU_VRAM_BUDGET_GB."""
    from .config import settings

    if device == "cpu" or not torch.cuda.is_available():
        return None
    effective_budget = (
        budget_gb if budget_gb is not None else settings.GPU_VRAM_BUDGET_GB
    )
    if effective_budget <= 0:
        return None
    total_bytes = get_cuda_total_vram_bytes(device_index)
    total_gb = total_bytes / _GIB if total_bytes > 0 else 0.0
    if total_gb <= 0:
        return None
    requested_fraction = (
        jev_fraction if jev_fraction is not None else settings.JEV_GPU_MEMORY_FRACTION
    )
    target_gb = min(total_gb, effective_budget * requested_fraction)
    fraction = round(max(0.05, min(1.0, target_gb / total_gb)), 4)
    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    logger.info(
        "Applied Jev process VRAM cap: %.4f (%.1fGB of %.1fGB) for GPU_VRAM_BUDGET_GB=%.1f",
        fraction,
        target_gb,
        total_gb,
        effective_budget,
    )
    return fraction
