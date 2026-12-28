"""Download and verify the single supported model set."""

from huggingface_hub import snapshot_download as hf_snapshot_download

from app.infrastructure import is_huggingface_offline
from app.services.asr.model_capabilities import ModelAsset, get_model_assets


def _download_modelscope_asset(asset: ModelAsset) -> None:
    from modelscope.hub.snapshot_download import snapshot_download

    kwargs = {
        "revision": asset.revision,
        "local_dir": asset.local_dir,
    }
    if not asset.download_all and asset.required_patterns:
        kwargs["allow_patterns"] = list(asset.required_patterns)
    snapshot_download(asset.model_id, **kwargs)


def download_tts_model() -> bool:
    """Download and verify Fun-CosyVoice3-0.5B-2512 weights into TTS_MODEL_PATH."""
    from pathlib import Path
    from app.services.asr.model_capabilities import get_tts_model_asset
    from app.utils.model_loader import ModelIntegritySpec, _check_model_integrity_spec

    asset = get_tts_model_asset()
    assert asset.local_dir is not None
    spec = ModelIntegritySpec(
        description=asset.description,
        path=Path(asset.local_dir),
        required_patterns=asset.required_patterns,
        min_total_size_bytes=asset.min_total_size_bytes,
    )
    if _check_model_integrity_spec(spec)["ok"]:
        print("TTS model already ready:", asset.local_dir)
        return True
    if is_huggingface_offline():
        print("Offline mode: TTS model files are missing at", asset.local_dir)
        return False
    try:
        _download_modelscope_asset(asset)
        print("Downloaded", asset.model_id, "to", asset.local_dir)
    except Exception as error:
        print("TTS model download failed:", asset.model_id, str(error))
        return False
    if not _check_model_integrity_spec(spec)["ok"]:
        print("TTS model integrity check failed after download:", asset.local_dir)
        return False
    print("TTS model is ready:", asset.local_dir)
    return True


def download_jev_model() -> bool:
    """Download and verify FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny weights into JEV_MODEL_PATH."""
    from pathlib import Path
    from app.services.asr.model_capabilities import get_jev_model_asset
    from app.utils.model_loader import ModelIntegritySpec, _check_model_integrity_spec

    asset = get_jev_model_asset()
    assert asset.local_dir is not None
    spec = ModelIntegritySpec(
        description=asset.description,
        path=Path(asset.local_dir),
        required_patterns=asset.required_patterns,
        alternative_required_patterns=asset.alternative_required_patterns,
        min_total_size_bytes=asset.min_total_size_bytes,
    )
    if _check_model_integrity_spec(spec)["ok"]:
        print("Jev model already ready:", asset.local_dir)
        return True
    if is_huggingface_offline():
        print("Offline mode: Jev model files are missing at", asset.local_dir)
        return False
    try:
        _download_modelscope_asset(asset)
        print("Downloaded", asset.model_id, "to", asset.local_dir)
    except Exception as error:
        print("Jev model download failed:", asset.model_id, str(error))
        return False
    if not _check_model_integrity_spec(spec)["ok"]:
        print("Jev model integrity check failed after download:", asset.local_dir)
        return False
    print("Jev model is ready:", asset.local_dir)
    return True


def check_all_models() -> list[tuple[str, str, str | None]]:
    from app.utils.model_loader import (
        _build_required_model_integrity_specs,
        _check_model_integrity_spec,
    )

    assets = get_model_assets()
    specs = _build_required_model_integrity_specs()
    return [
        (asset.model_id, asset.description, asset.revision)
        for asset, spec in zip(assets, specs, strict=True)
        if not _check_model_integrity_spec(spec)["ok"]
    ]


def download_models() -> bool:
    missing = check_all_models()
    if missing and is_huggingface_offline():
        print(
            "Offline mode: required model files are missing:",
            [item[0] for item in missing],
        )
        return False
    assets = get_model_assets()
    missing_ids = {item[0] for item in missing}
    for asset in assets:
        if asset.model_id not in missing_ids:
            continue
        try:
            if asset.hub == "modelscope":
                _download_modelscope_asset(asset)
            else:
                hf_snapshot_download(
                    asset.model_id, revision=asset.revision, local_dir=asset.local_dir
                )
            print("Downloaded", asset.model_id)
        except Exception as error:
            print("Model download failed:", asset.model_id, str(error))
            return False
    if check_all_models():
        print("Model integrity check failed after download")
        return False
    print("All required models are ready")
    return True
