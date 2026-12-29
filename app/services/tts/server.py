"""Private Fun-CosyVoice3-0.5B-2512 inference server (runs in /opt/venv-tts on 127.0.0.1:8003).

Exposes internal endpoints:
- GET  /health
- GET  /v1/config
- POST /v1/synthesize  (streaming raw int16 LE PCM chunks via chunked HTTP body)
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("tts-server")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    prompt_wav_path: str = Field(..., min_length=1)
    prompt_text: str = Field(default="")
    instruct: str = Field(default="")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    stream: bool = Field(default=True)


def _format_cosyvoice3_instruct(instruct: str) -> str:
    """Format instruction prompt for Fun-CosyVoice3-0.5B-2512 inference_instruct2."""
    cleaned = (instruct or "").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith("You are a helpful assistant."):
        cleaned = f"You are a helpful assistant. {cleaned}"
    if "<|endofprompt|>" not in cleaned:
        cleaned = f"{cleaned}<|endofprompt|>"
    return cleaned


def _format_cosyvoice3_prompt_text(prompt_text: str) -> str:
    cleaned = (prompt_text or "").strip()
    if "<|endofprompt|>" in cleaned:
        return cleaned
    return f"You are a helpful assistant.<|endofprompt|>{cleaned}"


_INLINE_PROSODY_TAG_RE = re.compile(
    r"\[(?:breath|quick_breath|sigh|laughter|cough|noise|clucking|accent|hissing|vocalized-noise|lipsmack|mn)\]"
    r"|</?(?:strong|laughter)>",
    flags=re.IGNORECASE,
)


def _has_cosyvoice_inline_tags(text: str) -> bool:
    return bool(_INLINE_PROSODY_TAG_RE.search(text or ""))


def _tensor_to_pcm16_bytes(speech: Any) -> bytes:
    """Convert a CosyVoice torch.Tensor or np.ndarray in [-1, 1] to mono int16 LE PCM."""
    if hasattr(speech, "detach"):
        arr = speech.detach().cpu().float().numpy()
    else:
        arr = np.asarray(speech, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr[0]
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _enable_offline_modelscope_cache_if_needed() -> None:
    """Force ModelScope snapshot_download(local_files_only=True) when offline & cached."""
    if os.getenv("HF_HUB_OFFLINE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return
    cache_root = os.getenv("MODELSCOPE_CACHE", "").strip()
    if not cache_root or not os.path.isdir(cache_root):
        return
    try:
        import modelscope
        import modelscope.hub.snapshot_download as ms_snap_mod

        orig_snap = ms_snap_mod.snapshot_download
        if getattr(orig_snap, "_asrserve_offline_wrapped", False):
            return

        def _offline_snapshot_download(*args, **kwargs):
            kwargs.setdefault("local_files_only", True)
            return orig_snap(*args, **kwargs)

        _offline_snapshot_download._asrserve_offline_wrapped = True  # type: ignore[attr-defined]
        ms_snap_mod.snapshot_download = _offline_snapshot_download
        if hasattr(modelscope, "snapshot_download"):
            modelscope.snapshot_download = _offline_snapshot_download
    except Exception as exc:
        logger.debug("Skipped offline ModelScope wrapper: %s", exc)


class CosyVoice3Engine:
    """Wraps Fun-CosyVoice3-0.5B-2512 with serialized GPU access and VRAM budget cap."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._model: Any = None
        self.sample_rate: int = 24000
        self.ready: bool = False

    def load(self) -> None:
        if self.ready:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(
                f"TTS model directory not found: {self.model_dir}. "
                "Download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 first."
            )

        # Ensure CosyVoice & Matcha-TTS repo paths are importable inside /opt/venv-tts.
        cosy_root = os.getenv("COSYVOICE_REPO_DIR", "/opt/CosyVoice")
        for extra_path in (
            cosy_root,
            os.path.join(cosy_root, "third_party", "Matcha-TTS"),
        ):
            if os.path.isdir(extra_path) and extra_path not in sys.path:
                sys.path.insert(0, extra_path)

        # Apply 24GB VRAM budget cap on larger GPUs (e.g. 48GB L20 simulating 24GB A5000).
        try:
            from app.core.device import apply_tts_vram_budget, detect_device

            device = detect_device(os.getenv("DEVICE", "cuda:0"))
            apply_tts_vram_budget(device)
        except Exception as exc:
            logger.warning("Skipping TTS VRAM budget cap: %s", exc)

        # Prevent wetext from querying modelscope.cn over the internet in air-gapped offline mode.
        _enable_offline_modelscope_cache_if_needed()

        # CosyVoice3 uses AutoModel (cosyvoice.cli.cosyvoice.AutoModel).
        from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore[import-not-found]

        logger.info("Loading Fun-CosyVoice3 from %s ...", self.model_dir)
        started = time.perf_counter()
        self._model = AutoModel(model_dir=self.model_dir)
        self.sample_rate = int(getattr(self._model, "sample_rate", 24000))
        self.ready = True
        logger.info(
            "Fun-CosyVoice3 ready in %.2fs (sample_rate=%d)",
            time.perf_counter() - started,
            self.sample_rate,
        )

    def _prepare_prompt_wav(self, prompt_wav_path: str) -> tuple[str, Optional[str]]:
        """Ensure prompt WAV is mono WAV >= self.sample_rate so CosyVoice load_wav never asserts."""
        try:
            import soundfile as sf

            info = sf.info(prompt_wav_path)
            if (
                info.format == "WAV"
                and info.channels == 1
                and info.samplerate >= self.sample_rate
            ):
                return prompt_wav_path, None
            import librosa

            audio, _ = librosa.load(prompt_wav_path, sr=self.sample_rate, mono=True)
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".wav"
            ) as tmp:
                temp_path = tmp.name
            sf.write(temp_path, audio, self.sample_rate, subtype="PCM_16")
            return temp_path, temp_path
        except Exception as exc:
            logger.debug("Prompt WAV pre-check skipped (%s): %s", prompt_wav_path, exc)
            return prompt_wav_path, None

    def synthesize_pcm_chunks(
        self,
        req: SynthesizeRequest,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[bytes]:
        if not self.ready or self._model is None:
            raise RuntimeError("CosyVoice3 engine is not loaded")
        if not os.path.isfile(req.prompt_wav_path):
            raise FileNotFoundError(f"Prompt audio not found: {req.prompt_wav_path}")

        from contextlib import nullcontext

        try:
            import torch

            ctx = torch.inference_mode()
        except Exception:
            ctx = nullcontext()

        effective_prompt_wav, temp_prompt_wav = self._prepare_prompt_wav(
            req.prompt_wav_path
        )
        try:
            with self._lock, ctx:
                if cancel_event is not None and cancel_event.is_set():
                    return
                use_text_frontend = not _has_cosyvoice_inline_tags(req.text)
                if not use_text_frontend:
                    logger.debug(
                        "CosyVoice3 inline tags detected; bypassing wetext text_frontend"
                    )
                instruct = _format_cosyvoice3_instruct(req.instruct)
                if instruct:
                    # Clone timbre from prompt_wav_path + control emotion/intonation/dialect via instruct!
                    try:
                        generator = self._model.inference_instruct2(
                            req.text,
                            instruct,
                            effective_prompt_wav,
                            stream=req.stream,
                            speed=req.speed,
                            text_frontend=use_text_frontend,
                        )
                    except TypeError:
                        generator = self._model.inference_instruct2(
                            req.text,
                            instruct,
                            effective_prompt_wav,
                            stream=req.stream,
                            speed=req.speed,
                        )
                else:
                    prompt_text = _format_cosyvoice3_prompt_text(req.prompt_text)
                    try:
                        generator = self._model.inference_zero_shot(
                            req.text,
                            prompt_text,
                            effective_prompt_wav,
                            stream=req.stream,
                            speed=req.speed,
                            text_frontend=use_text_frontend,
                        )
                    except TypeError:
                        generator = self._model.inference_zero_shot(
                            req.text,
                            prompt_text,
                            effective_prompt_wav,
                            stream=req.stream,
                            speed=req.speed,
                        )

                for item in generator:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    speech = item["tts_speech"] if isinstance(item, dict) else item
                    pcm = _tensor_to_pcm16_bytes(speech)
                    if pcm:
                        yield pcm
        finally:
            if temp_prompt_wav and os.path.exists(temp_prompt_wav):
                try:
                    os.remove(temp_prompt_wav)
                except OSError:
                    pass

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self.ready = False


def create_app(engine_factory=None) -> FastAPI:
    model_dir = os.getenv(
        "TTS_MODEL_PATH",
        str(Path(__file__).resolve().parents[3] / "models/tts/Fun-CosyVoice3-0.5B-2512"),
    )
    token = os.getenv("TTS_INTERNAL_TOKEN", "").strip()
    max_concurrent = max(1, int(os.getenv("TTS_MAX_CONCURRENT_REQUESTS", "2")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = (
            engine_factory(model_dir)
            if engine_factory is not None
            else CosyVoice3Engine(model_dir)
        )
        app.state.engine = engine
        app.state.semaphore = asyncio.Semaphore(max_concurrent)
        await asyncio.to_thread(engine.load)
        app.state.ready = bool(engine.ready)
        try:
            yield
        finally:
            app.state.ready = False
            engine.shutdown()

    app = FastAPI(title="Fun-CosyVoice3 TTS inference", lifespan=lifespan)
    app.state.ready = False

    def authorized(headers) -> bool:
        return not token or hmac.compare_digest(
            headers.get("authorization", ""), f"Bearer {token}"
        )

    @app.get("/health")
    async def health():
        ready = bool(app.state.ready)
        return JSONResponse(
            {
                "ready": ready,
                "model": "Fun-CosyVoice3-0.5B-2512",
                "sample_rate": getattr(app.state.engine, "sample_rate", 24000)
                if hasattr(app.state, "engine")
                else 24000,
            },
            status_code=200 if ready else 503,
        )

    @app.get("/v1/config")
    async def config(request: Request):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return {
            "ready": bool(app.state.ready),
            "model": "Fun-CosyVoice3-0.5B-2512",
            "sample_rate": getattr(app.state.engine, "sample_rate", 24000),
            "supports_instruct": True,
            "supports_zero_shot_clone": True,
            "supports_streaming": True,
        }

    @app.post("/v1/synthesize")
    async def synthesize(request: Request, body: SynthesizeRequest):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if not app.state.ready:
            return JSONResponse({"error": "TTS engine not ready"}, status_code=503)

        engine = app.state.engine
        sample_rate = int(getattr(engine, "sample_rate", 24000))

        async def pcm_stream():
            async with app.state.semaphore:
                queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(
                    maxsize=16
                )
                cancel_event = threading.Event()
                loop = asyncio.get_running_loop()

                async def _put_or_cancel(item: bytes | Exception | None) -> bool:
                    while not cancel_event.is_set():
                        try:
                            await asyncio.wait_for(queue.put(item), timeout=0.1)
                            return True
                        except asyncio.TimeoutError:
                            continue
                    return False

                def _producer() -> None:
                    try:
                        # Support custom mock engines whose synthesize_pcm_chunks takes 1 or 2 args.
                        try:
                            chunks = engine.synthesize_pcm_chunks(body, cancel_event)
                        except TypeError:
                            chunks = engine.synthesize_pcm_chunks(body)
                        for chunk in chunks:
                            if cancel_event.is_set():
                                break
                            ok = asyncio.run_coroutine_threadsafe(
                                _put_or_cancel(chunk), loop
                            ).result()
                            if not ok:
                                break
                    except Exception as exc:
                        if not cancel_event.is_set():
                            asyncio.run_coroutine_threadsafe(
                                _put_or_cancel(exc), loop
                            ).result()
                    finally:
                        if not cancel_event.is_set():
                            asyncio.run_coroutine_threadsafe(
                                _put_or_cancel(None), loop
                            ).result()

                worker = asyncio.create_task(asyncio.to_thread(_producer))
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        if isinstance(item, Exception):
                            raise item
                        yield item
                finally:
                    cancel_event.set()
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    await worker

        return StreamingResponse(
            pcm_stream(),
            media_type="application/octet-stream",
            headers={"X-Audio-Sample-Rate": str(sample_rate)},
        )

    return app
