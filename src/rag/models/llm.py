from __future__ import annotations

import asyncio
import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from rag.domain.models import TokenUsage

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass
class LLMResponse:
    text: str
    data: dict[str, Any] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMProvider(Protocol):
    model_fp: str
    backend: str

    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 800,
        json_schema: dict[str, Any] | None = None,
        images: list[bytes] | None = None,
    ) -> LLMResponse: ...


class FixtureProvider:
    """Offline fixture provider. It never fabricates answers from image content."""

    backend = "fixture"

    def __init__(self, model_fp: str) -> None:
        self.model_fp = model_fp

    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 800,
        json_schema: dict[str, Any] | None = None,
        images: list[bytes] | None = None,
    ) -> LLMResponse:
        if images:
            text = (
                "A page image was retrieved, but offline fixture mode cannot interpret image content. "
                "Configure a vision-capable provider backend for grounded visual answers."
            )
        else:
            text = ""
        return LLMResponse(text=text, data=None, usage=TokenUsage())


def _parse_json_payload(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    match = _FENCE_RE.search(stripped)
    candidate = match.group(1) if match else stripped
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


class OpenAICompatibleProvider:
    backend = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        model_fp: str,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.model_fp = model_fp
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 800,
        json_schema: dict[str, Any] | None = None,
        images: list[bytes] | None = None,
    ) -> LLMResponse:
        if images:
            content: Any = [{"type": "text", "text": user}]
            for raw in images:
                encoded = base64.b64encode(raw).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        else:
            content = user
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": json_schema, "strict": False},
            }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"transient provider status {response.status_code}", request=response.request, response=response
                    )
                response.raise_for_status()
                body = response.json()
                message = body["choices"][0]["message"]
                text = message.get("content") or ""
                if isinstance(text, list):
                    text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
                raw_usage = body.get("usage") or {}
                usage = TokenUsage(
                    input_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
                    output_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
                    estimated_cost_usd=None,
                )
                return LLMResponse(text=text, data=_parse_json_payload(text), usage=usage)
            except Exception as exc:  # noqa: BLE001 - provider errors are normalised below
                last_error = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"LLM provider failed after retries: {type(last_error).__name__}")
