"""Zero-dependency standard-library client and OpenAI SDK helpers for Hemmingway APIs."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

__version__ = "1.0.0"

CLOUD_BASE_URL = "https://cloud.hemmingway.io/v1"
WRITING_BASE_URL = "https://hemmingway.io/v1"
UNLOCKED_BASE_URL = "https://wise.hemmingway.io/v1"

DEFAULT_CLOUD_MODEL = "qwen4-35b"
DEFAULT_WRITING_MODEL = "hemmingway-1.5"

__all__ = [
    "__version__",
    "CLOUD_BASE_URL",
    "WRITING_BASE_URL",
    "UNLOCKED_BASE_URL",
    "DEFAULT_CLOUD_MODEL",
    "DEFAULT_WRITING_MODEL",
    "HemmingwayError",
    "HemmingwayAPIError",
    "HemmingwayCloudClient",
    "HemmingwayWritingClient",
    "create_openai_client",
    "create_async_openai_client",
]


class HemmingwayError(Exception):
    """Base exception for Hemmingway client errors."""


class HemmingwayAPIError(HemmingwayError):
    """Raised when the Hemmingway API returns a non-2xx HTTP status."""

    def __init__(self, status: int, message: str, body: Optional[Any] = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body


class HemmingwayCloudClient:
    """Zero-dependency OpenAI-compatible HTTP client using Python's standard library."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = CLOUD_BASE_URL,
        default_model: str = DEFAULT_CLOUD_MODEL,
        timeout: float = 60.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("HEMMINGWAY_API_KEY", "")
        if not resolved_key:
            raise HemmingwayError(
                "Missing API key. Pass api_key=... or set the HEMMINGWAY_API_KEY environment variable."
            )
        self.api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})

    def __enter__(self) -> "HemmingwayCloudClient":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"hemmingway-python/{__version__}",
        }
        headers.update(self.extra_headers)
        return headers

    def _open_url(self, req: urllib.request.Request):
        host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=self.timeout)
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _request_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with self._open_url(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            parsed: Any = None
            msg = raw or str(exc)
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                    msg = parsed["error"].get("message") or msg
            except json.JSONDecodeError:
                pass
            raise HemmingwayAPIError(exc.code, msg, body=parsed) from exc

    def models(self) -> Dict[str, Any]:
        """List available models from GET /models."""
        return self._request_json("GET", "/models")

    def chat_completions(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a non-streaming chat completion via POST /chat/completions."""
        body: Dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if tools is not None:
            body["tools"] = tools
        if response_format is not None:
            body["response_format"] = response_format
        if extra_body:
            body.update(extra_body)
        return self._request_json("POST", "/chat/completions", body)

    def complete(self, prompt: str, *, system: Optional[str] = None, **kwargs: Any) -> str:
        """Convenience helper that returns the assistant's text string for a single prompt."""
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        res = self.chat_completions(messages, **kwargs)
        return res["choices"][0]["message"]["content"]

    def stream_chat_completions(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream SSE JSON chunks from POST /chat/completions."""
        body: Dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": True,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        try:
            with self._open_url(req) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    yield json.loads(payload)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise HemmingwayAPIError(exc.code, raw or str(exc)) from exc


class HemmingwayWritingClient(HemmingwayCloudClient):
    """Preset client targeting https://hemmingway.io/v1 with hemmingway-1.5."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = WRITING_BASE_URL,
        default_model: str = DEFAULT_WRITING_MODEL,
        timeout: float = 60.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            default_model=default_model,
            timeout=timeout,
            extra_headers=extra_headers,
        )


def create_openai_client(
    api_key: Optional[str] = None,
    base_url: str = CLOUD_BASE_URL,
    **kwargs: Any,
) -> Any:
    """Return an official `openai.OpenAI` client configured for Hemmingway."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            'The official "openai" package is required for create_openai_client(). '
            'Install it with: pip install "hemmingway[openai]"'
        ) from exc
    resolved_key = api_key if api_key is not None else os.environ.get("HEMMINGWAY_API_KEY", "")
    return OpenAI(api_key=resolved_key, base_url=base_url, **kwargs)


def create_async_openai_client(
    api_key: Optional[str] = None,
    base_url: str = CLOUD_BASE_URL,
    **kwargs: Any,
) -> Any:
    """Return an official `openai.AsyncOpenAI` client configured for Hemmingway."""
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise ImportError(
            'The official "openai" package is required for create_async_openai_client(). '
            'Install it with: pip install "hemmingway[openai]"'
        ) from exc
    resolved_key = api_key if api_key is not None else os.environ.get("HEMMINGWAY_API_KEY", "")
    return AsyncOpenAI(api_key=resolved_key, base_url=base_url, **kwargs)
