"""LLM provider runner — adapts different LLM APIs to a common interface."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

import httpx

# Statuses that mean "the provider is busy or the connection wobbled", not "the
# request was wrong". A benchmark run is dozens of calls deep, so one of these
# would otherwise end the run and lose every turn already paid for.
TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _status_code(exc: BaseException) -> Optional[int]:
    """The HTTP status an SDK exception carries, if it carries one."""
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after(exc: BaseException) -> Optional[float]:
    """Seconds the provider asked us to wait, when it said so."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        return None


def is_transient(exc: BaseException) -> bool:
    """True when retrying the same call could plausibly succeed."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    status = _status_code(exc)
    return status is not None and status in TRANSIENT_STATUS


class LLMRunner:
    """Unified interface for calling LLMs across providers.

    A transient provider error (a timeout, a dropped connection, a 429 or a
    5xx) is retried with exponential backoff, honouring ``Retry-After`` when the
    provider sends one. A call that still fails raises, so the benchmark records
    an honest error instead of a silently short run.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 30.0,
        request_timeout: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        **kwargs: Any,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.kwargs = kwargs
        # Extra attempts after the first, so 3 means up to 4 calls.
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self.retry_max_delay = max(0.0, float(retry_max_delay))
        self.request_timeout = float(request_timeout)
        self._sleep = sleep
        self.total_tokens = 0
        self.total_calls = 0
        self.total_retries = 0

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        """Call the LLM and return the response text."""
        provider = self._detect_provider()
        return self._with_retries(provider, system_prompt, user_prompt)

    def _with_retries(self, provider: str, system_prompt: str, user_prompt: str) -> str:
        attempt = 0
        while True:
            try:
                if provider == "openai":
                    return self._call_openai(system_prompt, user_prompt)
                if provider == "anthropic":
                    return self._call_anthropic(system_prompt, user_prompt)
                raise ValueError(f"Unknown provider for model: {self.model}")
            except Exception as exc:
                if attempt >= self.max_retries or not is_transient(exc):
                    raise
                delay = min(self.retry_max_delay,
                            self.retry_base_delay * (2 ** attempt))
                asked = _retry_after(exc)
                if asked is not None:
                    delay = min(self.retry_max_delay, max(delay, asked))
                attempt += 1
                self.total_retries += 1
                self._sleep(delay)

    def _detect_provider(self) -> str:
        model_lower = self.model.lower()
        if any(m in model_lower for m in ["gpt", "o1", "o3", "o4"]):
            return "openai"
        if any(m in model_lower for m in ["claude", "sonnet", "haiku", "opus"]):
            return "anthropic"
        # Default: try openai-compatible
        return "openai"

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")

        api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
        base_url = self.base_url or os.environ.get("OPENAI_BASE_URL")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set (pass --api-key or set env var)")

        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url

        client = OpenAI(api_key=api_key, timeout=self.request_timeout, **kwargs)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.kwargs.get("temperature", 0.7),
            max_tokens=self.kwargs.get("max_tokens", 2048),
        )
        self.total_tokens += response.usage.total_tokens if response.usage else 0
        self.total_calls += 1
        content = response.choices[0].message.content or ""
        # Reasoning models may put output in reasoning_content with empty content
        if not content and hasattr(response.choices[0].message, "reasoning_content"):
            reasoning = response.choices[0].message.reasoning_content or ""
            if reasoning:
                content = reasoning
        return content

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic")

        api_key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        client = anthropic.Anthropic(api_key=api_key, timeout=self.request_timeout)
        response = client.messages.create(
            model=self.model,
            max_tokens=self.kwargs.get("max_tokens", 2048),
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=self.kwargs.get("temperature", 0.7),
        )
        tokens = (response.usage.input_tokens + response.usage.output_tokens
                   if response.usage else 0)
        self.total_tokens += tokens
        self.total_calls += 1
        # A reply is a list of blocks, and the text is not always the first one:
        # a reasoning or tool block can come before it, and a long answer is
        # split across several text blocks. Joining the text blocks keeps the
        # whole answer, and keeps a non-text block from being read as one.
        parts = [getattr(block, "text", "") or ""
                 for block in (response.content or [])
                 if getattr(block, "type", None) == "text"]
        return "".join(parts)


class MockLLMRunner:
    """Mock runner for testing — returns canned responses."""

    def __init__(self, responses: Optional[list[str]] = None):
        self.responses = responses or []
        self.call_count = 0
        self.total_tokens = 0
        self.total_calls = 0

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
        else:
            resp = '{"action": "skip", "reasoning": "no response configured"}'
        self.call_count += 1
        self.total_calls += 1
        return resp
