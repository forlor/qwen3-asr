"""Private Qwen-Audio-3.1-Jev inference server (runs in /opt/venv-jev on 127.0.0.1:8004).

Exposes internal endpoints:
- GET  /health
- GET  /v1/config
- POST /v1/decide
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import inspect
import logging
import os
import sys
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .presets import JevTaskSpec, get_preset_tasks

logger = logging.getLogger("jev-server")


class DecideRequest(BaseModel):
    audio_path: Optional[str] = Field(default=None)
    audio_pcm_base64: Optional[str] = Field(default=None)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    tasks: list[JevTaskSpec] = Field(default_factory=list)
    presets: list[str] = Field(default_factory=list)


def _extract_primary_answer(raw: Any) -> Any:
    """Unwrap common Qwen-Audio-Jev response envelopes like {'answers': {'q1': ...}}."""
    if isinstance(raw, dict):
        answers = raw.get("answers")
        if isinstance(answers, dict) and answers:
            if "q1" in answers:
                return answers["q1"]
            return next(iter(answers.values()))
        if "answer" in raw and len(raw) <= 4:
            return raw
    return raw


def _coerce_float(value: Any) -> Optional[float]:
    try:
        num = float(value)
        return num if num == num else None
    except (TypeError, ValueError):
        return None


def _normalize_jev_output(spec: JevTaskSpec, raw: Any) -> dict[str, Any]:
    """Normalize Qwen-Audio-Jev predict() output into a stable schema across SDK versions."""
    payload = _extract_primary_answer(raw)
    base: dict[str, Any] = {
        "id": spec.id,
        "task": spec.task,
        "category": spec.category,
    }

    if spec.task == "noul":
        label = "uncertain"
        yes_prob: Optional[float] = None
        no_prob: Optional[float] = None
        confidence: Optional[float] = None

        if isinstance(payload, dict):
            raw_label = str(
                payload.get("label")
                or payload.get("answer")
                or payload.get("prediction")
                or ""
            ).strip().lower()
            probs = payload.get("probs") or payload.get("probabilities") or {}
            if isinstance(probs, dict):
                for k, v in probs.items():
                    kl = str(k).strip().lower()
                    fv = _coerce_float(v)
                    if fv is None:
                        continue
                    if kl in {"yes", "true", "1", "positive"}:
                        yes_prob = fv
                    elif kl in {"no", "false", "0", "negative"}:
                        no_prob = fv
            if yes_prob is None:
                yes_prob = _coerce_float(
                    payload.get("yes_prob", payload.get("prob_yes"))
                )
            if no_prob is None:
                no_prob = _coerce_float(
                    payload.get("no_prob", payload.get("prob_no"))
                )
            confidence = _coerce_float(
                payload.get("confidence", payload.get("score"))
            )
            if raw_label in {"yes", "true", "1", "positive"}:
                label = "yes"
            elif raw_label in {"no", "false", "0", "negative"}:
                label = "no"
            elif raw_label in {"uncertain", "unknown", "unsure"}:
                label = "uncertain"
            elif yes_prob is not None:
                label = "yes" if yes_prob >= 0.5 else "no"
        elif isinstance(payload, bool):
            label = "yes" if payload else "no"
            yes_prob = 1.0 if payload else 0.0
            no_prob = 0.0 if payload else 1.0
        elif isinstance(payload, str):
            low = payload.strip().lower()
            if low.startswith("yes"):
                label = "yes"
            elif low.startswith("no"):
                label = "no"

        if yes_prob is None and no_prob is not None:
            yes_prob = max(0.0, min(1.0, 1.0 - no_prob))
        if no_prob is None and yes_prob is not None:
            no_prob = max(0.0, min(1.0, 1.0 - yes_prob))
        if yes_prob is None:
            yes_prob = 0.85 if label == "yes" else (0.15 if label == "no" else 0.5)
        if no_prob is None:
            no_prob = max(0.0, min(1.0, 1.0 - yes_prob))
        if confidence is None:
            confidence = max(yes_prob, no_prob)

        base.update(
            {
                "label": label,
                "yes_prob": round(float(yes_prob), 4),
                "no_prob": round(float(no_prob), 4),
                "confidence": round(float(confidence), 4),
            }
        )
        return base

    if spec.task == "choice":
        choices = list(spec.choices or [])
        label = ""
        probabilities: dict[str, float] = {}
        confidence = 0.0

        if isinstance(payload, dict):
            raw_label = str(
                payload.get("label")
                or payload.get("answer")
                or payload.get("choice")
                or payload.get("prediction")
                or ""
            ).strip()
            probs = payload.get("probs") or payload.get("probabilities") or {}
            if isinstance(probs, dict):
                for k, v in probs.items():
                    fv = _coerce_float(v)
                    if fv is not None:
                        probabilities[str(k)] = round(fv, 4)
            conf = _coerce_float(payload.get("confidence", payload.get("score")))
            if conf is not None:
                confidence = conf
            label = raw_label
        elif isinstance(payload, str):
            label = payload.strip()

        if not label and probabilities:
            label = max(probabilities.items(), key=lambda item: item[1])[0]
        if choices and label:
            low_map = {c.lower(): c for c in choices}
            if label.lower() in low_map:
                label = low_map[label.lower()]
            else:
                for c in choices:
                    if c.lower() in label.lower():
                        label = c
                        break
        if confidence <= 0.0:
            if label and label in probabilities:
                confidence = probabilities[label]
            elif probabilities:
                confidence = max(probabilities.values())
            elif label:
                confidence = 0.8

        base.update(
            {
                "label": label or (choices[0] if choices else "unknown"),
                "probabilities": probabilities,
                "confidence": round(float(confidence), 4),
            }
        )
        return base

    # score task
    score_values = list(spec.score_values or [1, 2, 3, 4, 5])
    score_val: Optional[float] = None
    probabilities = {}
    confidence = 0.0

    if isinstance(payload, dict):
        score_val = _coerce_float(
            payload.get("score")
            if payload.get("score") is not None
            else payload.get("expected_score", payload.get("answer", payload.get("value")))
        )
        probs = payload.get("probs") or payload.get("probabilities") or {}
        if isinstance(probs, dict):
            for k, v in probs.items():
                fv = _coerce_float(v)
                if fv is not None:
                    probabilities[str(k)] = round(fv, 4)
        conf = _coerce_float(payload.get("confidence"))
        if conf is not None:
            confidence = conf
    else:
        score_val = _coerce_float(payload)

    if score_val is None and probabilities:
        weighted = 0.0
        total_p = 0.0
        for k, v in probabilities.items():
            kn = _coerce_float(k)
            if kn is not None:
                weighted += kn * v
                total_p += v
        if total_p > 0:
            score_val = weighted / total_p
    if score_val is None:
        score_val = float(score_values[len(score_values) // 2])
    if confidence <= 0.0:
        confidence = max(probabilities.values()) if probabilities else 0.8

    base.update(
        {
            "score": round(float(score_val), 3),
            "scale": [min(score_values), max(score_values)],
            "probabilities": probabilities,
            "confidence": round(float(confidence), 4),
        }
    )
    return base


def _pcm16_to_temp_wav(pcm_bytes: bytes, sample_rate: int) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        path = tmp.name
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return path


class JevEngine:
    """Wraps FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny with serialized GPU access and VRAM cap."""

    def __init__(
        self,
        model_dir: str,
        variant: str = "qwen-audio-3.1-jev-tiny",
    ) -> None:
        self.model_dir = model_dir
        self.variant = variant
        self._lock = threading.Lock()
        self._model: Any = None
        self.ready: bool = False

    def load(self) -> None:
        if self.ready:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(
                f"Jev model directory not found: {self.model_dir}. "
                "Download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny first."
            )

        jev_root = os.getenv("JEV_REPO_DIR", "/opt/Qwen-Audio-Jev")
        for extra_path in (jev_root, os.path.join(jev_root, "src")):
            if os.path.isdir(extra_path) and extra_path not in sys.path:
                sys.path.insert(0, extra_path)

        device = os.getenv("DEVICE", "cuda:0")
        try:
            from app.core.device import apply_jev_vram_budget, detect_device

            device = detect_device(device)
            apply_jev_vram_budget(device)
        except Exception as exc:
            logger.warning("Skipping Jev VRAM budget cap: %s", exc)

        import torch
        from qwen_audio_jev import JevModel  # type: ignore[import-not-found]

        logger.info(
            "Loading Qwen-Audio-Jev (%s) from %s on %s ...",
            self.variant,
            self.model_dir,
            device,
        )
        started = time.perf_counter()
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        sig = inspect.signature(JevModel.__init__)
        params = set(sig.parameters.keys())
        kwargs: dict[str, Any] = {}
        if "checkpoint" in params:
            kwargs["checkpoint"] = self.model_dir
        elif "model_path" in params:
            kwargs["model_path"] = self.model_dir
        elif "model_name_or_path" in params:
            kwargs["model_name_or_path"] = self.model_dir
        if "variant" in params:
            kwargs["variant"] = self.variant
        if "device" in params:
            kwargs["device"] = device
        if "dtype" in params:
            kwargs["dtype"] = dtype
        elif "torch_dtype" in params:
            kwargs["torch_dtype"] = dtype

        if kwargs:
            self._model = JevModel(**kwargs)
        else:
            self._model = JevModel(self.model_dir)
        self.ready = True
        logger.info(
            "Qwen-Audio-Jev ready in %.2fs (variant=%s)",
            time.perf_counter() - started,
            self.variant,
        )

    def _predict_single(self, audio_path: str, spec: JevTaskSpec) -> Any:
        predict_fn = self._model.predict
        try:
            params = set(inspect.signature(predict_fn).parameters.keys())
        except (TypeError, ValueError):
            params = set()

        question = spec.question
        kwargs: dict[str, Any] = {"audio": audio_path, "task": spec.task}
        if spec.task == "choice" and spec.choices:
            if "choices" in params:
                kwargs["choices"] = spec.choices
            elif "options" in params:
                kwargs["options"] = spec.choices
            else:
                options_str = ", ".join(spec.choices)
                question = f"{question} Options: [{options_str}]."
        kwargs["question"] = question

        if spec.task == "score":
            if spec.criteria and (not params or "criteria" in params):
                kwargs["criteria"] = spec.criteria
            if spec.score_values and (not params or "score_values" in params):
                kwargs["score_values"] = spec.score_values

        return predict_fn(**kwargs)

    def decide(
        self, audio_path: str, tasks: list[JevTaskSpec]
    ) -> dict[str, dict[str, Any]]:
        if not self.ready or self._model is None:
            raise RuntimeError("Jev engine is not loaded")
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            import torch

            ctx = torch.inference_mode()
        except Exception:
            ctx = nullcontext()

        results: dict[str, dict[str, Any]] = {}
        with self._lock, ctx:
            for spec in tasks:
                raw = self._predict_single(audio_path, spec)
                results[spec.id] = _normalize_jev_output(spec, raw)
        return results

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self.ready = False


def create_app(engine_factory=None) -> FastAPI:
    model_dir = os.getenv(
        "JEV_MODEL_PATH",
        str(Path(__file__).resolve().parents[3] / "models/jev/Qwen-Audio-3.1-Jev-Tiny"),
    )
    variant = os.getenv("JEV_MODEL_VARIANT", "qwen-audio-3.1-jev-tiny").strip()
    token = os.getenv("JEV_INTERNAL_TOKEN", "").strip()
    max_concurrent = max(1, int(os.getenv("JEV_MAX_CONCURRENT_REQUESTS", "4")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = (
            engine_factory(model_dir, variant)
            if engine_factory is not None
            else JevEngine(model_dir, variant=variant)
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

    app = FastAPI(title="Qwen-Audio-3.1-Jev inference", lifespan=lifespan)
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
                "model": "Qwen-Audio-3.1-Jev-Tiny",
                "variant": variant,
            },
            status_code=200 if ready else 503,
        )

    @app.get("/v1/config")
    async def config(request: Request):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return {
            "ready": bool(app.state.ready),
            "model": "Qwen-Audio-3.1-Jev-Tiny",
            "variant": variant,
            "supported_tasks": ["noul", "choice", "score"],
        }

    @app.post("/v1/decide")
    async def decide(request: Request, body: DecideRequest):
        if not authorized(request.headers):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        if not app.state.ready:
            return JSONResponse({"error": "Jev engine not ready"}, status_code=503)

        resolved_tasks: list[JevTaskSpec] = []
        if body.presets:
            try:
                resolved_tasks.extend(get_preset_tasks(body.presets))
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        if body.tasks:
            seen_ids = {t.id for t in resolved_tasks}
            for task in body.tasks:
                if task.id not in seen_ids:
                    resolved_tasks.append(task)
                    seen_ids.add(task.id)
        if not resolved_tasks:
            return JSONResponse(
                {"error": "At least one task or preset must be provided"},
                status_code=400,
            )

        temp_wav: Optional[str] = None
        target_audio_path = (body.audio_path or "").strip()
        if not target_audio_path:
            if not body.audio_pcm_base64:
                return JSONResponse(
                    {"error": "Either audio_path or audio_pcm_base64 is required"},
                    status_code=400,
                )
            try:
                pcm_bytes = base64.b64decode(body.audio_pcm_base64)
            except Exception as exc:
                return JSONResponse(
                    {"error": f"Invalid audio_pcm_base64: {exc}"}, status_code=400
                )
            if not pcm_bytes:
                return JSONResponse(
                    {"error": "Decoded audio_pcm_base64 is empty"}, status_code=400
                )
            temp_wav = _pcm16_to_temp_wav(pcm_bytes, body.sample_rate)
            target_audio_path = temp_wav
        elif not os.path.isfile(target_audio_path):
            return JSONResponse(
                {"error": f"audio_path does not exist: {target_audio_path}"},
                status_code=400,
            )

        started = time.perf_counter()
        try:
            async with app.state.semaphore:
                results = await asyncio.to_thread(
                    app.state.engine.decide, target_audio_path, resolved_tasks
                )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "model": variant,
                "elapsed_ms": elapsed_ms,
                "results": results,
            }
        except Exception as exc:
            logger.exception("Jev decide failed: %s", exc)
            return JSONResponse({"error": str(exc)}, status_code=500)
        finally:
            if temp_wav and os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

    return app
