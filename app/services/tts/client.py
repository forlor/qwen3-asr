"""Async HTTP client for the private Fun-CosyVoice3 TTS inference process (:8003)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException

logger = logging.getLogger(__name__)


class TTSClient:
    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        internal_token: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self._base_url = base_url
        self._token = internal_token
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout_sec(),
                limits=httpx.Limits(
                    max_connections=32, max_keepalive_connections=16
                ),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    @property
    def base_url(self) -> str:
        url = self._base_url if self._base_url is not None else settings.TTS_URL
        return url.strip().rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self) -> dict[str, str]:
        token = (
            self._token if self._token is not None else settings.TTS_INTERNAL_TOKEN
        )
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _timeout_sec(self) -> float:
        return (
            self._timeout if self._timeout is not None else settings.TTS_TIMEOUT_SECONDS
        )

    async def health(self) -> dict[str, Any]:
        if not self.is_configured:
            return {"ready": False, "configured": False}
        try:
            client = self._get_client()
            resp = await client.get(
                f"{self.base_url}/health", headers=self._headers(), timeout=3.0
            )
            data = resp.json() if resp.content else {}
            data["configured"] = True
            data["ready"] = resp.status_code == 200 and bool(data.get("ready"))
            return data
        except Exception as exc:
            return {"ready": False, "configured": True, "error": str(exc)}

    async def stream_pcm(
        self,
        *,
        text: str,
        prompt_wav_path: str,
        prompt_text: str = "",
        instruct: str = "",
        speed: float = 1.0,
        stream: bool = True,
    ) -> tuple[int, AsyncIterator[bytes]]:
        if not self.is_configured:
            raise DefaultServerErrorException(
                "TTS service is not enabled or TTS_URL is not configured (set ENABLE_TTS=true)"
            )
        payload = {
            "text": text,
            "prompt_wav_path": prompt_wav_path,
            "prompt_text": prompt_text,
            "instruct": instruct,
            "speed": speed,
            "stream": stream,
        }
        client = self._get_client()
        req = client.build_request(
            "POST",
            f"{self.base_url}/v1/synthesize",
            headers=self._headers(),
            json=payload,
        )
        resp = await client.send(req, stream=True)
        if resp.status_code >= 400:
            body = await resp.aread()
            await resp.aclose()
            raise DefaultServerErrorException(
                f"TTS engine returned HTTP {resp.status_code}: {body.decode(errors='ignore')[:300]}"
            )
        sample_rate = int(resp.headers.get("X-Audio-Sample-Rate", "24000"))

        async def _iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    if chunk:
                        yield chunk
            finally:
                await resp.aclose()

        return sample_rate, _iter()
