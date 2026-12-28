"""Async HTTP client for the Qwen-Audio-3.1-Jev inference service (:8004 or external)."""

from __future__ import annotations

import base64
import logging
from typing import Any, Optional

import httpx

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException

from .presets import JevTaskSpec

logger = logging.getLogger(__name__)


class JevClient:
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
        url = self._base_url if self._base_url is not None else settings.JEV_URL
        return url.strip().rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self) -> dict[str, str]:
        token = (
            self._token if self._token is not None else settings.JEV_INTERNAL_TOKEN
        )
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _timeout_sec(self) -> float:
        return (
            self._timeout if self._timeout is not None else settings.JEV_TIMEOUT_SECONDS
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

    async def _post_decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.is_configured:
            raise DefaultServerErrorException(
                "Jev service is not enabled or JEV_URL is not configured (set ENABLE_JEV=true or JEV_URL)"
            )
        client = self._get_client()
        try:
            resp = await client.post(
                f"{self.base_url}/v1/decide",
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise DefaultServerErrorException(
                f"Failed to contact Jev service at {self.base_url}: {exc}"
            ) from exc
        if resp.status_code >= 400:
            raise DefaultServerErrorException(
                f"Jev service returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json()

    async def decide_file(
        self,
        *,
        audio_path: str,
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "audio_path": audio_path,
            "tasks": [t.model_dump(exclude_none=True) for t in (tasks or [])],
            "presets": list(presets or []),
        }
        return await self._post_decide(payload)

    async def decide_pcm(
        self,
        *,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "audio_pcm_base64": base64.b64encode(pcm_bytes).decode("ascii"),
            "sample_rate": sample_rate,
            "tasks": [t.model_dump(exclude_none=True) for t in (tasks or [])],
            "presets": list(presets or []),
        }
        return await self._post_decide(payload)

    async def decide_windows(
        self,
        *,
        audio_path: str,
        windows: list[dict[str, Any]],
        tasks: Optional[list[JevTaskSpec]] = None,
        presets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "audio_path": audio_path,
            "windows": windows,
            "tasks": [t.model_dump(exclude_none=True) for t in (tasks or [])],
            "presets": list(presets or []),
        }
        return await self._post_decide(payload)
