"""Composable sidecar runner (speakers, translation, TTS, monitor) for realtime WebSocket sessions."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import suppress
from typing import Any, Awaitable, Callable, Optional

from app.core.exceptions import APIException
from app.services.asr.text_corrector import RealtimeTextCorrectionWorker
from app.services.jev import get_jev_service
from app.services.monitor import RealtimeMonitorBridge, get_monitor_service
from app.services.translation import RealtimeTranslationBridge, get_translation_service
from app.services.tts import RealtimeTTSBridge, get_tts_service
from app.services.voices import get_voice_service

from .protocol import StreamConfig, StreamError

logger = logging.getLogger(__name__)

SendFn = Callable[..., Awaitable[None]]


def _build_translator(config: StreamConfig) -> Optional[RealtimeTranslationBridge]:
    if not (config.translation and config.translation.enabled):
        return None
    mt_service = get_translation_service()
    if not mt_service.is_configured:
        raise StreamError(
            "translation_unavailable",
            "Realtime translation requested but TRANSLATION_API_BASE is not configured",
            503,
        )
    return RealtimeTranslationBridge(
        direction=config.translation.direction,
        glossary=config.translation.glossary,
        context=config.context,
        service=mt_service,
    )


def _build_tts(
    config: StreamConfig, has_translator: bool
) -> tuple[Optional[RealtimeTTSBridge], bool]:
    if not (config.tts and config.tts.enabled):
        return None, False
    tts_service = get_tts_service()
    if not tts_service.is_configured:
        raise StreamError(
            "tts_unavailable",
            "Realtime TTS requested but TTS service is not enabled (set ENABLE_TTS=true)",
            503,
        )
    if config.tts.source == "translated" and not has_translator:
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
    bridge = RealtimeTTSBridge(
        voice_id=voice_id,
        prompt_wav_path=prompt_wav_path,
        prompt_text=prompt_text,
        instruct=config.tts.instruct,
        speed=config.tts.speed,
        auto_prosody=config.tts.auto_prosody,
        audio_format=config.tts.format,
        service=tts_service,
    )
    feed_from_mt = has_translator and (config.tts.source in {"auto", "translated"})
    return bridge, feed_from_mt


def _build_monitor(config: StreamConfig) -> Optional[RealtimeMonitorBridge]:
    if not (config.monitor and config.monitor.enabled):
        return None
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
    return get_monitor_service().create_realtime_bridge(
        session_id=config.monitor.session_id or f"ws-{uuid.uuid4().hex[:12]}",
        scene=config.monitor.scene,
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


def _build_text_corrector(
    config: StreamConfig, monitor_bridge: Optional[RealtimeMonitorBridge]
) -> Optional[RealtimeTextCorrectionWorker]:
    if not (config.text_correction and config.text_correction.enabled):
        return None
    if not get_translation_service().is_configured:
        raise StreamError(
            "text_correction_unavailable",
            "ASR semantic correction requested but TRANSLATION_API_BASE is not configured",
            503,
        )
    scene = (
        config.monitor.scene
        if (config.monitor and config.monitor.enabled)
        else "general"
    )
    return RealtimeTextCorrectionWorker(
        scene=scene,
        hotwords=config._normalized_hotwords(),
        on_corrected=(
            monitor_bridge.update_utterance_text
            if monitor_bridge is not None
            else None
        ),
    )


class RealtimeSidecarRunner:
    """Manages optional speaker, translation, TTS, and monitor workers for one WS session."""

    def __init__(self, config: StreamConfig, *, speaker_cls: type) -> None:
        self.translator = _build_translator(config)
        self.tts_bridge, self.tts_feed_from_translation = _build_tts(
            config, has_translator=self.translator is not None
        )
        self.monitor_bridge = _build_monitor(config)
        self.text_corrector = _build_text_corrector(config, self.monitor_bridge)
        max_spk = None
        if config.monitor and config.monitor.enabled:
            from app.services.monitor.scenes import get_scene_profile

            max_spk = get_scene_profile(config.monitor.scene).max_speakers
        try:
            self.speakers = speaker_cls(max_speakers=max_spk) if max_spk is not None else speaker_cls()
        except TypeError:
            self.speakers = speaker_cls()

        self._speaker_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)
        self._speaker_done = asyncio.Event()
        self._speaker_end_queued = False

        self._translation_queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=64)
        self._translation_done = asyncio.Event()
        if self.translator is None:
            self._translation_done.set()

        self._tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(maxsize=64)
        self._tts_done = asyncio.Event()
        if self.tts_bridge is None:
            self._tts_done.set()

        self._monitor_queue: asyncio.Queue[dict | None] = asyncio.Queue(maxsize=16)
        self._monitor_done = asyncio.Event()
        if self.monitor_bridge is None:
            self._monitor_done.set()

        self._tasks: list[asyncio.Task[None]] = []
        self._start_ms = 0
        self._spoken = False
        self._asr_buffers: dict[int, str] = {}

    def enrich_ready_payload(self, ready: dict[str, Any], max_seconds: int) -> dict[str, Any]:
        payload = dict(
            ready,
            max_session_seconds=max_seconds,
            speaker_diarization=self.speakers.model is not None,
            translation=self.translator is not None,
            tts=self.tts_bridge is not None,
            monitor=self.monitor_bridge is not None,
            text_correction=self.text_corrector is not None,
        )
        if self.tts_bridge is not None:
            payload["tts_voice"] = self.tts_bridge.voice_id
            payload["tts_format"] = self.tts_bridge.audio_format
        if self.monitor_bridge is not None:
            payload["monitor_session_id"] = self.monitor_bridge.session_id
        return payload

    def start(self, send_fn: SendFn) -> None:
        self._tasks = [
            asyncio.create_task(self._run_speakers(send_fn)),
            asyncio.create_task(self._run_translations(send_fn)),
            asyncio.create_task(self._run_tts(send_fn)),
            asyncio.create_task(self._run_monitor(send_fn)),
        ]
        if self.text_corrector is not None:
            self._tasks.append(asyncio.create_task(self.text_corrector.run(send_fn)))

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def on_audio_frame(self, data: bytes) -> None:
        if self.speakers.model is not None:
            await asyncio.wait_for(self._speaker_queue.put(data), 5)
        if self.monitor_bridge is not None and self.monitor_bridge.feed_audio(data):
            pcm_win, w_start, w_end = self.monitor_bridge.snapshot_audio_window(mark_evaluated=True)
            with suppress(asyncio.QueueFull):
                self._monitor_queue.put_nowait(
                    {"pcm": pcm_win, "start_sec": w_start, "end_sec": w_end, "excerpt": "", "trigger": "periodic"}
                )

    async def on_audio_end(self) -> None:
        if not self._speaker_end_queued:
            self._speaker_end_queued = True
            await asyncio.wait_for(self._speaker_queue.put(None), 5)

    async def on_asr_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Process a non-final ASR event, returning inline events (sensitive_hit + speakers)."""
        delta = str(event.get("delta") or "")
        utt_idx = int(event.get("utterance", 0))
        inline_events: list[dict[str, Any]] = []

        if delta and self.tts_bridge is not None and not self.tts_feed_from_translation:
            self._asr_buffers[utt_idx] = self._asr_buffers.get(utt_idx, "") + delta
        if delta and self.text_corrector is not None:
            self.text_corrector.on_delta(utt_idx, delta)
        if delta and self.monitor_bridge is not None:
            new_hits = self.monitor_bridge.scan_delta(delta)
            if new_hits:
                inline_events.append({"type": "sensitive_hit", "utterance": utt_idx, "hits": new_hits})

        self._spoken = self._spoken or bool(delta.strip())
        if event.get("utterance_end"):
            if self._spoken:
                speech_start = event.get("speech_start_ms")
                utt_start_ms = (
                    max(self._start_ms, int(speech_start))
                    if (speech_start is not None and int(speech_start) < int(event["audio_ms"]))
                    else self._start_ms
                )
                self.speakers.utterance(utt_idx, utt_start_ms, event["audio_ms"])
            if self.tts_bridge is not None and not self.tts_feed_from_translation:
                utt_text = self._asr_buffers.pop(utt_idx, "").strip()
                if utt_text:
                    await asyncio.wait_for(self._tts_queue.put((utt_idx, utt_text)), 10)
            if self.text_corrector is not None:
                self.text_corrector.on_utterance_end(utt_idx)
            if self.monitor_bridge is not None:
                fin_hits, excerpt, all_hits = self.monitor_bridge.finalize_utterance(
                    utterance_idx=utt_idx
                )
                if fin_hits:
                    inline_events.append({"type": "sensitive_hit", "utterance": utt_idx, "hits": fin_hits})
                if excerpt or all_hits:
                    pcm_win, w_start, w_end = self.monitor_bridge.snapshot_audio_window(mark_evaluated=True)
                    with suppress(asyncio.QueueFull):
                        self._monitor_queue.put_nowait(
                            {
                                "pcm": pcm_win,
                                "start_sec": w_start,
                                "end_sec": w_end,
                                "excerpt": excerpt,
                                "hits": all_hits,
                                "trigger": "utterance_end",
                            }
                        )
            self._start_ms, self._spoken = event["audio_ms"], False

        if not event.get("done") and self.translator is not None:
            await asyncio.wait_for(self._translation_queue.put(event), 5)

        speaker_events = self.speakers.ready()
        if self.monitor_bridge is not None:
            for spk_ev in speaker_events:
                if spk_ev.get("speaker") and spk_ev.get("utterance") is not None:
                    self.monitor_bridge.attach_speaker(
                        int(spk_ev["utterance"]), str(spk_ev["speaker"])
                    )
        inline_events.extend(speaker_events)
        return inline_events

    async def flush_before_done(
        self, final_event: dict[str, Any], send_fn: SendFn
    ) -> list[dict[str, Any]]:
        """Drain speakers, translation, TTS, and monitor in strict order before sending done."""
        await self.on_audio_end()
        if self.translator is not None:
            await asyncio.wait_for(self._translation_queue.put(final_event), 5)
            await asyncio.wait_for(self._translation_queue.put(None), 5)
            await asyncio.wait_for(self._translation_done.wait(), 30)
        if self.tts_bridge is not None:
            if not self.tts_feed_from_translation:
                for idx in sorted(list(self._asr_buffers.keys())):
                    cleaned = self._asr_buffers.pop(idx, "").strip()
                    if cleaned:
                        await asyncio.wait_for(self._tts_queue.put((idx, cleaned)), 10)
            await asyncio.wait_for(self._tts_queue.put(None), 5)
            await asyncio.wait_for(self._tts_done.wait(), 60)
        await asyncio.wait_for(self._speaker_done.wait(), 30)
        trailing_speakers = self.speakers.ready()
        if self.text_corrector is not None:
            await self.text_corrector.flush()
        if self.monitor_bridge is not None:
            if self.monitor_bridge.has_unevaluated_tail():
                utt_idx = int(final_event.get("utterance", 0))
                fin_hits, excerpt, all_hits = self.monitor_bridge.finalize_utterance(
                    utterance_idx=utt_idx
                )
                self._notify_speakers_to_monitor(trailing_speakers)
                if fin_hits:
                    await send_fn(
                        {"type": "sensitive_hit", "utterance": utt_idx, "hits": fin_hits}
                    )
                pcm_win, w_start, w_end = self.monitor_bridge.snapshot_audio_window(mark_evaluated=True)
                if pcm_win or excerpt or all_hits:
                    await asyncio.wait_for(
                        self._monitor_queue.put(
                            {
                                "pcm": pcm_win,
                                "start_sec": w_start,
                                "end_sec": w_end,
                                "excerpt": excerpt,
                                "hits": all_hits,
                                "trigger": "session_end",
                            }
                        ),
                        5,
                    )
            else:
                self._notify_speakers_to_monitor(trailing_speakers)
            await asyncio.wait_for(self._monitor_queue.put(None), 5)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._monitor_done.wait(), 15)
        return trailing_speakers + self.speakers.ready()

    async def _run_speakers(self, send_fn: SendFn) -> None:
        try:
            while True:
                item = await self._speaker_queue.get()
                if item is None:
                    self.speakers.ended = True
                    events = await self.speakers.advance()
                    self._notify_speakers_to_monitor(events)
                    await send_fn(*events)
                    return
                self.speakers.feed(item)
                events = await self.speakers.advance()
                self._notify_speakers_to_monitor(events)
                await send_fn(*events)
        finally:
            self._speaker_done.set()

    def _notify_speakers_to_monitor(self, events: list[dict[str, Any]]) -> None:
        if self.monitor_bridge is None:
            return
        for spk_ev in events:
            if spk_ev.get("speaker") and spk_ev.get("utterance") is not None:
                self.monitor_bridge.attach_speaker(
                    int(spk_ev["utterance"]), str(spk_ev["speaker"])
                )

    async def _run_translations(self, send_fn: SendFn) -> None:
        if self.translator is None:
            return
        try:
            while True:
                ev = await self._translation_queue.get()
                if ev is None:
                    return
                out_events = await self.translator.on_asr_event(ev)
                if out_events:
                    await send_fn(*out_events)
                    if self.tts_bridge is not None and self.tts_feed_from_translation:
                        for out_ev in out_events:
                            if out_ev.get("type") == "translation_final":
                                translated = str(out_ev.get("translated_text") or "").strip()
                                if translated:
                                    await asyncio.wait_for(
                                        self._tts_queue.put((int(out_ev["utterance"]), translated)), 10
                                    )
        finally:
            self._translation_done.set()

    async def _run_tts(self, send_fn: SendFn) -> None:
        if self.tts_bridge is None:
            return
        try:
            while True:
                item = await self._tts_queue.get()
                if item is None:
                    return
                utt_idx, text = item
                async for out_ev in self.tts_bridge.synthesize_utterance(utt_idx, text):
                    await send_fn(out_ev)
        finally:
            self._tts_done.set()

    async def _run_monitor(self, send_fn: SendFn) -> None:
        if self.monitor_bridge is None:
            return
        try:
            while True:
                item = await self._monitor_queue.get()
                if item is None:
                    return
                out_events = await self.monitor_bridge.evaluate_window(
                    pcm_bytes=item.get("pcm"),
                    start_sec=item.get("start_sec"),
                    end_sec=item.get("end_sec"),
                    transcript_excerpt=str(item.get("excerpt") or ""),
                    extra_hits=item.get("hits"),
                    trigger=str(item.get("trigger") or "periodic"),
                )
                if out_events:
                    await send_fn(*out_events)
        except Exception as exc:
            logger.warning("Realtime monitor worker error: %s", exc)
        finally:
            self._monitor_done.set()
