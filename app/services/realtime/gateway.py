"""Public native WebSocket relay; delegates sidecars to RealtimeSidecarRunner."""

import asyncio
import logging
import time
from contextlib import suppress

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.core.config import settings
from app.core.metrics import get_metrics
from app.core.security import validate_websocket_token

from .client import open_stream, receive_event
from .protocol import (
    SAMPLE_RATE,
    StreamConfig,
    StreamError,
    supervise,
    validate_pcm,
)
from .sidecars import RealtimeSidecarRunner
from .speakers import SpeakerStream

logger = logging.getLogger(__name__)


def _effective_max_seconds(upstream_limit: int) -> int:
    limits = [
        limit
        for limit in (settings.REALTIME_MAX_SESSION_SECONDS, upstream_limit)
        if limit > 0
    ]
    return min(limits) if limits else 0


def _map_stream_error(error: Exception) -> tuple[str, str]:
    if isinstance(error, StreamError):
        return error.code, str(error)
    if isinstance(error, (ValidationError, ValueError)):
        return "invalid_config", "Invalid stream configuration"
    if isinstance(error, asyncio.TimeoutError):
        return "session_timeout", "Session timed out or consumer is too slow"
    logger.exception("Realtime gateway failed")
    return "stream_failed", "Realtime session failed"


async def handle_stream(websocket: WebSocket):
    valid, _ = validate_websocket_token(websocket)
    if not valid:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    metrics = get_metrics()
    metrics.realtime_session_start()
    session_started_at = time.perf_counter()
    first_token_recorded = False
    try:
        config = StreamConfig.model_validate(
            await asyncio.wait_for(websocket.receive_json(), 10)
        )
        sidecars = RealtimeSidecarRunner(config, speaker_cls=SpeakerStream)

        async with open_stream(config) as (upstream, ready):
            lock = asyncio.Lock()
            max_seconds = _effective_max_seconds(int(ready.get("max_session_seconds", 0)))

            async def send(*events):
                async with lock:
                    for event in events:
                        await asyncio.wait_for(websocket.send_json(event), 10)

            await send(sidecars.enrich_ready_payload(ready, max_seconds))
            sidecars.start(send)

            async def send_audio():
                samples = 0
                ended = False
                while True:
                    message = await asyncio.wait_for(websocket.receive(), 30)
                    if message["type"] == "websocket.disconnect":
                        return
                    if ended:
                        raise StreamError(
                            "session_finished", "No messages are allowed after end"
                        )
                    data = message.get("bytes")
                    if data is not None:
                        samples += validate_pcm(data)
                        if max_seconds > 0 and samples > max_seconds * SAMPLE_RATE:
                            raise StreamError(
                                "session_limit", "Session audio duration limit exceeded"
                            )
                        await asyncio.wait_for(upstream.send(data), 5)
                        await sidecars.on_audio_frame(data)
                    elif message.get("text") == "end":
                        ended = True
                        await asyncio.wait_for(upstream.send("end"), 5)
                        await sidecars.on_audio_end()
                    else:
                        raise StreamError(
                            "invalid_message", "Send int16 PCM frames or the text end"
                        )

            async def send_results():
                nonlocal first_token_recorded
                while True:
                    event = await receive_event(upstream)
                    if not first_token_recorded and event.get("delta"):
                        first_token_recorded = True
                        metrics.record_realtime_ttft_ms(
                            (time.perf_counter() - session_started_at) * 1000.0
                        )
                    inline_events = await sidecars.on_asr_event(event)
                    if event["done"]:
                        if inline_events:
                            await send(*inline_events)
                        trailing_speakers = await sidecars.flush_before_done(event, send)
                        await send(*trailing_speakers, event)
                        return
                    await send(event, *inline_events)

            try:
                await supervise(send_audio(), send_results())
            finally:
                await sidecars.close()
    except WebSocketDisconnect:
        pass
    except Exception as error:
        code, message = _map_stream_error(error)
        with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
            await asyncio.wait_for(
                websocket.send_json({"error": message, "code": code}), 2
            )
    finally:
        metrics.realtime_session_end()
        with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
            await asyncio.wait_for(websocket.close(), 2)
