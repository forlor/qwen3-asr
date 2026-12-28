"""Manage API and inference processes in one shared Python environment."""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("single-container")
ENGINE_URL = "http://127.0.0.1:8001/health"
TTS_URL_HEALTH = "http://127.0.0.1:8003/health"
JEV_URL_HEALTH = "http://127.0.0.1:8004/health"


def _tts_enabled() -> bool:
    return os.environ.get("ENABLE_TTS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_tts_python() -> str:
    configured = os.environ.get("TTS_PYTHON", "/opt/venv-tts/bin/python").strip()
    if configured and Path(configured).is_file():
        return configured
    return sys.executable


def _jev_enabled() -> bool:
    return os.environ.get("ENABLE_JEV", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_jev_python() -> str:
    configured = os.environ.get("JEV_PYTHON", "/opt/venv-jev/bin/python").strip()
    if configured and Path(configured).is_file():
        return configured
    return sys.executable


def api_url() -> str:
    return f"http://127.0.0.1:{int(os.environ.get('PORT', '8000'))}/health"


@dataclass
class Service:
    name: str
    command: list[str]
    url: str
    ready_key: str
    env: dict[str, str]


def _resolve_healthcheck_token() -> str:
    single = (os.environ.get("API_KEY") or "").strip()
    if single:
        return single
    raw_keys = (os.environ.get("API_KEYS") or "").strip()
    if not raw_keys:
        return ""
    for entry in raw_keys.split(","):
        item = entry.strip()
        if not item:
            continue
        token = item.split(":", 1)[1].strip() if ":" in item else item
        if token:
            return token
    return ""


def healthy(url: str, ready_key: str) -> bool:
    try:
        headers = {}
        if url == api_url():
            token = _resolve_healthcheck_token()
            if token:
                headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=3) as response:
            payload = json.load(response)
            return (
                response.status == 200
                and isinstance(payload, dict)
                and payload.get(ready_key) is True
            )
    except (OSError, ValueError, urllib.error.URLError):
        return False


def check_children(children: list[tuple[str, subprocess.Popen]]) -> None:
    for name, process in children:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"{name} exited unexpectedly with status {code}")


def stop_child(name: str, process: subprocess.Popen, grace_seconds: float) -> None:
    logger.info("Stopping %s (pid=%s)", name, process.pid)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        logger.warning("%s did not stop in time; killing its process group", name)
    finally:
        # Also reap descendants if a failed group leader left inference workers.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run(
    services: list[Service],
    stop: threading.Event,
    *,
    startup_timeout: float = 600,
    grace_seconds: float = 20,
) -> int:
    children = []
    try:
        for service in services:
            if stop.is_set():
                return 0
            logger.info("Starting %s", service.name)
            process = subprocess.Popen(
                service.command, env=service.env, start_new_session=True
            )
            children.append((service.name, process))
            deadline = time.monotonic() + startup_timeout
            while not stop.is_set():
                check_children(children)
                if healthy(service.url, service.ready_key):
                    logger.info("%s ready", service.name)
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{service.name} startup timed out")
                stop.wait(0.5)
        if not stop.is_set():
            logger.info("ASR ready: %s", api_url())
        while not stop.wait(0.5):
            check_children(children)
        return 0
    except Exception:
        logger.exception("ASR service failed; stopping the whole container")
        return 1
    finally:
        # Stop admissions before shutting down the model and releasing GPU memory.
        for name, process in reversed(children):
            stop_child(name, process, grace_seconds)


def services() -> list[Service]:
    from app.services.realtime.openai_protocol import MAX_EVENT_BYTES

    repo_root = str(Path(__file__).resolve().parents[1])
    engine_env = dict(os.environ)
    engine_env.pop("PYTHONHOME", None)
    engine_env.update(
        {
            "PYTHONPATH": repo_root,
            "VLLM_PLUGINS": "",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    api_env = dict(os.environ)
    api_env.pop("PYTHONHOME", None)
    api_env.update(
        {
            "PYTHONPATH": repo_root,
            "VLLM_PLUGINS": "",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "R2T2_URL": "http://127.0.0.1:8001",
        }
    )
    result = [
        Service(
            "r2t2",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.services.realtime.server:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8001",
                "--ws-max-size",
                "65536",
                "--ws-max-queue",
                "8",
                "--ws-ping-interval",
                "10",
                "--ws-ping-timeout",
                "20",
            ],
            ENGINE_URL,
            "ready",
            engine_env,
        ),
    ]
    if _tts_enabled():
        tts_env = dict(os.environ)
        tts_env.pop("PYTHONHOME", None)
        tts_updates = {
            "PYTHONPATH": repo_root,
            "COSYVOICE_REPO_DIR": os.environ.get(
                "COSYVOICE_REPO_DIR", "/opt/CosyVoice"
            ),
        }
        wetext_cache = os.environ.get("TTS_MODELSCOPE_CACHE", "/opt/wetext-cache")
        if wetext_cache and Path(wetext_cache).is_dir():
            tts_updates["MODELSCOPE_CACHE"] = wetext_cache
        tts_env.update(tts_updates)
        api_env["TTS_URL"] = "http://127.0.0.1:8003"
        result.append(
            Service(
                "tts",
                [
                    _resolve_tts_python(),
                    "-m",
                    "uvicorn",
                    "app.services.tts.server:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8003",
                ],
                TTS_URL_HEALTH,
                "ready",
                tts_env,
            )
        )
    if _jev_enabled():
        jev_env = dict(os.environ)
        jev_env.pop("PYTHONHOME", None)
        jev_env.update(
            {
                "PYTHONPATH": repo_root,
                "JEV_REPO_DIR": os.environ.get("JEV_REPO_DIR", "/opt/Qwen-Audio-Jev"),
            }
        )
        api_env["JEV_URL"] = "http://127.0.0.1:8004"
        result.append(
            Service(
                "jev",
                [
                    _resolve_jev_python(),
                    "-m",
                    "uvicorn",
                    "app.services.jev.server:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8004",
                ],
                JEV_URL_HEALTH,
                "ready",
                jev_env,
            )
        )
    result.append(
        Service(
            "api",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                os.environ.get("PORT", "8000"),
                "--ws-max-size",
                str(MAX_EVENT_BYTES),
                "--ws-max-queue",
                "8",
            ],
            api_url(),
            "model_loaded",
            api_env,
        )
    )
    return result


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    if not (os.environ.get("HF_ENDPOINT") or "").strip():
        os.environ.pop("HF_ENDPOINT", None)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthcheck", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--download-tts-model", action="store_true")
    parser.add_argument("--download-jev-model", action="store_true")
    args = parser.parse_args()
    if args.healthcheck:
        tts_ok = (not _tts_enabled()) or healthy(TTS_URL_HEALTH, "ready")
        jev_ok = (not _jev_enabled()) or healthy(JEV_URL_HEALTH, "ready")
        return (
            0
            if healthy(ENGINE_URL, "ready")
            and tts_ok
            and jev_ok
            and healthy(api_url(), "model_loaded")
            else 1
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s"
    )
    if args.download_tts_model:
        from app.utils.download_models import download_tts_model

        return 0 if download_tts_model() else 1
    if args.download_jev_model:
        from app.utils.download_models import download_jev_model

        return 0 if download_jev_model() else 1
    from app.bootstrap import ensure_models_downloaded

    if args.download_models:
        return 0 if ensure_models_downloaded() else 1
    from app.core.config import settings
    from app.core.device import detect_device

    try:
        device = detect_device(settings.DEVICE)
    except (RuntimeError, ValueError) as exc:
        logger.error("Invalid inference device: %s", exc)
        return 1
    os.environ["DEVICE"] = device
    logger.info(
        "Inference device: %s; shared R2T2; alignment_mode=%s",
        device,
        settings.ALIGNMENT_MODE,
    )
    if not ensure_models_downloaded():
        return 1
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    return run(services(), stop)


if __name__ == "__main__":
    raise SystemExit(main())
