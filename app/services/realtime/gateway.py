"""Public native WebSocket relay; no local models or text postprocessors."""

import asyncio
import logging
import time
import uuid
from contextlib import suppress

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.core.config import settings
from app.core.exceptions import APIException
from app.core.metrics import get_metrics
from app.core.security import validate_websocket_token
from app.services.jev import get_jev_service
from app.services.monitor import RealtimeMonitorBridge, get_monitor_service
from app.services.translation import RealtimeTranslationBridge, get_translation_service
from app.services.tts import RealtimeTTSBridge, get_tts_service
from app.services.voices import get_voice_service

from .client import open_stream, receive_event
from .protocol import (
    SAMPLE_RATE,
    StreamConfig,
    StreamError,
    supervise,
    validate_pcm,
)
from .speakers import SpeakerStream

logger = logging.getLogger(__name__)


def _effective_max_seconds(upstream_limit: int) -> int:
    limits = [
        limit
        for limit in (settings.REALTIME_MAX_SESSION_SECONDS, upstream_limit)
        if limit > 0
    ]
    return min(limits) if limits else 0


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
        translator: RealtimeTranslationBridge | None = None
        if config.translation and config.translation.enabled:
            mt_service = get_translation_service()
            if not mt_service.is_configured:
                raise StreamError(
                    "translation_unavailable",
                    "Realtime translation requested but TRANSLATION_API_BASE is not configured",
                    503,
                )
            translator = RealtimeTranslationBridge(
                direction=config.translation.direction,
                glossary=config.translation.glossary,
                context=config.context,
                service=mt_service,
            )

        tts_bridge: RealtimeTTSBridge | None = None
        tts_feed_from_translation = False
        if config.tts and config.tts.enabled:
            tts_service = get_tts_service()
            if not tts_service.is_configured:
                raise StreamError(
                    "tts_unavailable",
                    "Realtime TTS requested but TTS service is not enabled (set ENABLE_TTS=true)",
                    503,
                )
            if config.tts.source == "translated" and translator is None:
                raise StreamError(
                    "invalid_config",
                    "tts.source='translated' requires translation.enabled=true",
                    400,
                )
            try:
                voice_id, prompt_wav_path, prompt_text = get_voice_service().resolve_voice(
                    config.tts.voice
                )
            except APIException as exc:
                raise StreamError("invalid_voice", exc.message, 400) from exc
            tts_bridge = RealtimeTTSBridge(
                voice_id=voice_id,
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
                instruct=config.tts.instruct,
                speed=config.tts.speed,
                auto_prosody=config.tts.auto_prosody,
                audio_format=config.tts.format,
                service=tts_service,
            )
            tts_feed_from_translation = (translator is not None) and (
                config.tts.source in {"auto", "translated"}
            )

        monitor_bridge: RealtimeMonitorBridge | None = None
        if config.monitor and config.monitor.enabled:
            if config.monitor.webhook_url and not config.monitor.webhook_url.startswith(
                ("http://", "https://")
            ):
                raise StreamError(
                    "invalid_config",
                    "monitor.webhook_url must start with http:// or https://",
                    400,
                )
            if (
                config.monitor.enable_jev
                and config.monitor.strict_jev
                and not get_jev_service().is_configured
            ):
                raise StreamError(
                    "jev_unavailable",
                    "Realtime Jev monitoring requested with strict_jev=true but Jev is not configured",
                    503,
                )
            mon_session_id = (
                config.monitor.session_id or f"ws-{uuid.uuid4().hex[:12]}"
            )
            monitor_bridge = get_monitor_service().create_realtime_bridge(
                session_id=mon_session_id,
                enable_keywords=config.monitor.enable_keywords,
                enable_pinyin=config.monitor.enable_pinyin,
                enable_jev=config.monitor.enable_jev,
                strict_jev=config.monitor.strict_jev,
                enable_llm_review=config.monitor.enable_llm_review,
                jev_presets=config.monitor.jev_presets,
                jev_interval_sec=config.monitor.jev_interval_sec,
                alert_threshold=config.monitor.alert_threshold,
                webhook_url=config.monitor.webhook_url,
                keyword_categories=config.monitor.keyword_categories,
            )

        speakers = SpeakerStream()
        async with open_stream(config) as (upstream, ready):
            lock = asyncio.Lock()
            max_seconds = _effective_max_seconds(int(ready.get("max_session_seconds", 0)))
            speaker_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)
            speaker_done = asyncio.Event()
            speaker_end_queued = False
            translation_queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=64)
            translation_done = asyncio.Event()
            if translator is None:
                translation_done.set()
            tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(maxsize=64)
            tts_done = asyncio.Event()
            if tts_bridge is None:
                tts_done.set()
            monitor_queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=16)
            monitor_done = asyncio.Event()
            if monitor_bridge is None:
                monitor_done.set()

            async def send(*events):
                async with lock:  # Audio, translation, TTS, and monitor tasks share one WS.
                    for event in events:
                        await asyncio.wait_for(websocket.send_json(event), 10)

            ready_payload = dict(
                ready,
                max_session_seconds=max_seconds,
                speaker_diarization=speakers.model is not None,
                translation=translator is not None,
                tts=tts_bridge is not None,
                monitor=monitor_bridge is not None,
            )
            if tts_bridge is not None:
                ready_payload["tts_voice"] = tts_bridge.voice_id
                ready_payload["tts_format"] = tts_bridge.audio_format
            if monitor_bridge is not None:
                ready_payload["monitor_session_id"] = monitor_bridge.session_id
            await send(ready_payload)

            async def run_monitor():
                if monitor_bridge is None:
                    return
                try:
                    while True:
                        item = await monitor_queue.get()
                        if item is None:
                            return
                        out_events = await monitor_bridge.evaluate_window(
                            pcm_bytes=item.get("pcm"),
                            start_sec=item.get("start_sec"),
                            end_sec=item.get("end_sec"),
                            transcript_excerpt=str(item.get("excerpt") or ""),
                            trigger=str(item.get("trigger") or "periodic"),
                        )
                        if out_events:
                            await send(*out_events)
                except Exception as exc:
                    logger.warning("Realtime monitor worker error: %s", exc)
                finally:
                    monitor_done.set()

            monitor_task = asyncio.create_task(run_monitor())

            async def run_tts():
                if tts_bridge is None:
                    return
                try:
                    while True:
                        item = await tts_queue.get()
                        if item is None:
                            return
                        utt_idx, text = item
                        async for out_ev in tts_bridge.synthesize_utterance(
                            utt_idx, text
                        ):
                            await send(out_ev)
                finally:
                    tts_done.set()

            tts_task = asyncio.create_task(run_tts())

            async def run_translations():
                if translator is None:
                    return
                try:
                    while True:
                        ev = await translation_queue.get()
                        if ev is None:
                            return
                        out_events = await translator.on_asr_event(ev)
                        if out_events:
                            await send(*out_events)
                            if tts_bridge is not None and tts_feed_from_translation:
                                for out_ev in out_events:
                                    if out_ev.get("type") == "translation_final":
                                        translated = str(
                                            out_ev.get("translated_text") or ""
                                        ).strip()
                                        if translated:
                                            await asyncio.wait_for(
                                                tts_queue.put(
                                                    (int(out_ev["utterance"]), translated)
                                                ),
                                                10,
                                            )
                finally:
                    translation_done.set()

            translation_task = asyncio.create_task(run_translations())

            async def run_speakers():
                try:
                    while True:
                        item = await speaker_queue.get()
                        if item is None:
                            speakers.ended = True
                            await send(*await speakers.advance())
                            return
                        speakers.feed(item)
                        await send(*await speakers.advance())
                finally:
                    speaker_done.set()

            speaker_task = asyncio.create_task(run_speakers())

            async def send_audio():
                nonlocal speaker_end_queued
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
                        if speakers.model is not None:
                            await asyncio.wait_for(speaker_queue.put(data), 5)
                        if monitor_bridge is not None and monitor_bridge.feed_audio(data):
                            pcm_win, w_start, w_end = monitor_bridge.snapshot_audio_window()
                            try:
                                monitor_queue.put_nowait(
                                    {
                                        "pcm": pcm_win,
                                        "start_sec": w_start,
                                        "end_sec": w_end,
                                        "excerpt": "",
                                        "trigger": "periodic",
                                    }
                                )
                            except asyncio.QueueFull:
                                # Non-blocking: coalesce slow periodic windows so ASR never stalls.
                                pass
                    elif message.get("text") == "end":
                        ended = True
                        await asyncio.wait_for(upstream.send("end"), 5)
                        if not speaker_end_queued:
                            speaker_end_queued = True
                            await asyncio.wait_for(speaker_queue.put(None), 5)
                    else:
                        raise StreamError(
                            "invalid_message", "Send int16 PCM frames or the text end"
                        )

            async def send_results():
                nonlocal speaker_end_queued, first_token_recorded
                start_ms, spoken = 0, False
                asr_buffers: dict[int, str] = {}
                while True:
                    event = await receive_event(upstream)
                    if not first_token_recorded and event.get("delta"):
                        first_token_recorded = True
                        metrics.record_realtime_ttft_ms(
                            (time.perf_counter() - session_started_at) * 1000.0
                        )
                    delta = str(event.get("delta") or "")
                    utt_idx = int(event.get("utterance", 0))
                    if delta and tts_bridge is not None and not tts_feed_from_translation:
                        asr_buffers[utt_idx] = asr_buffers.get(utt_idx, "") + delta
                    monitor_hits_to_send: list[dict] = []
                    if delta and monitor_bridge is not None:
                        new_hits = monitor_bridge.scan_delta(delta)
                        if new_hits:
                            monitor_hits_to_send.append(
                                {
                                    "type": "sensitive_hit",
                                    "utterance": utt_idx,
                                    "hits": new_hits,
                                }
                            )
                    spoken = spoken or bool(delta.strip())
                    if event["utterance_end"]:
                        if spoken:
                            speakers.utterance(
                                utt_idx, start_ms, event["audio_ms"]
                            )
                        if tts_bridge is not None and not tts_feed_from_translation:
                            utt_text = asr_buffers.pop(utt_idx, "").strip()
                            if utt_text:
                                await asyncio.wait_for(
                                    tts_queue.put((utt_idx, utt_text)), 10
                                )
                        if monitor_bridge is not None:
                            fin_hits, excerpt = monitor_bridge.finalize_utterance("")
                            if fin_hits:
                                monitor_hits_to_send.append(
                                    {
                                        "type": "sensitive_hit",
                                        "utterance": utt_idx,
                                        "hits": fin_hits,
                                    }
                                )
                            if excerpt or fin_hits:
                                pcm_win, w_start, w_end = monitor_bridge.snapshot_audio_window()
                                try:
                                    monitor_queue.put_nowait(
                                        {
                                            "pcm": pcm_win,
                                            "start_sec": w_start,
                                            "end_sec": w_end,
                                            "excerpt": excerpt,
                                            "trigger": "utterance_end",
                                        }
                                    )
                                except asyncio.QueueFull:
                                    pass
                        start_ms, spoken = event["audio_ms"], False
                    if event["done"]:
                        if monitor_hits_to_send:
                            await send(*monitor_hits_to_send)
                        # Flush speakers, translation, TTS, and monitor before done.
                        if not speaker_end_queued:
                            speaker_end_queued = True
                            await asyncio.wait_for(speaker_queue.put(None), 5)
                        if translator is not None:
                            await asyncio.wait_for(translation_queue.put(event), 5)
                            await asyncio.wait_for(translation_queue.put(None), 5)
                            await asyncio.wait_for(translation_done.wait(), 30)
                        if tts_bridge is not None:
                            if not tts_feed_from_translation:
                                for idx in sorted(list(asr_buffers.keys())):
                                    cleaned = asr_buffers.pop(idx, "").strip()
                                    if cleaned:
                                        await asyncio.wait_for(
                                            tts_queue.put((idx, cleaned)), 10
                                        )
                            await asyncio.wait_for(tts_queue.put(None), 5)
                            await asyncio.wait_for(tts_done.wait(), 60)
                        if monitor_bridge is not None:
                            fin_hits, excerpt = monitor_bridge.finalize_utterance("")
                            if fin_hits:
                                await send(
                                    {
                                        "type": "sensitive_hit",
                                        "utterance": utt_idx,
                                        "hits": fin_hits,
                                    }
                                )
                            pcm_win, w_start, w_end = monitor_bridge.snapshot_audio_window()
                            if pcm_win or excerpt or fin_hits:
                                await asyncio.wait_for(
                                    monitor_queue.put(
                                        {
                                            "pcm": pcm_win,
                                            "start_sec": w_start,
                                            "end_sec": w_end,
                                            "excerpt": excerpt,
                                            "trigger": "session_end",
                                        }
                                    ),
                                    5,
                                )
                            await asyncio.wait_for(monitor_queue.put(None), 5)
                            with suppress(asyncio.TimeoutError):
                                await asyncio.wait_for(monitor_done.wait(), 15)
                        await asyncio.wait_for(speaker_done.wait(), 30)
                        await send(*speakers.ready(), event)
                        return
                    await send(event, *monitor_hits_to_send, *speakers.ready())
                    if translator is not None:
                        await asyncio.wait_for(translation_queue.put(event), 5)

            try:
                await supervise(send_audio(), send_results())
            finally:
                speaker_task.cancel()
                translation_task.cancel()
                tts_task.cancel()
                monitor_task.cancel()
                await asyncio.gather(
                    speaker_task,
                    translation_task,
                    tts_task,
                    monitor_task,
                    return_exceptions=True,
                )
    except WebSocketDisconnect:
        pass
    except Exception as error:
        if isinstance(error, StreamError):
            code, message = error.code, str(error)
        elif isinstance(error, (ValidationError, ValueError)):
            code, message = "invalid_config", "Invalid stream configuration"
        elif isinstance(error, asyncio.TimeoutError):
            code, message = (
                "session_timeout",
                "Session timed out or consumer is too slow",
            )
        else:
            logger.exception("Realtime gateway failed")
            code, message = "stream_failed", "Realtime session failed"
        with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
            await asyncio.wait_for(
                websocket.send_json({"error": message, "code": code}), 2
            )
    finally:
        metrics.realtime_session_end()
        with suppress(WebSocketDisconnect, RuntimeError, OSError, TimeoutError):
            await asyncio.wait_for(websocket.close(), 2)
