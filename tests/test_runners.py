"""Runner resilience tests. No network: the provider call is replaced."""

import httpx
import pytest

from cab.runners import LLMRunner, is_transient


class FakeProviderError(Exception):
    """Stands in for an SDK error: a status, and maybe response headers."""

    def __init__(self, status_code=None, headers=None):
        super().__init__(f"provider said {status_code}")
        self.status_code = status_code
        if headers is not None:
            self.response = type("Response", (), {"headers": headers,
                                                  "status_code": status_code})()


class FakeHeaders(dict):
    def get(self, key, default=None):
        return super().get(key.lower(), default)


def make_runner(calls, **kwargs):
    """A runner whose provider call is the scripted list `calls`.

    Each item is either an exception to raise or the text to return.
    """
    slept = []
    runner = LLMRunner(model="gpt-4o", sleep=slept.append,
                       retry_base_delay=1.0, **kwargs)
    seen = {"n": 0}

    def fake_call(system_prompt, user_prompt):
        seen["n"] += 1
        item = calls[min(seen["n"] - 1, len(calls) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item

    runner._call_openai = fake_call
    return runner, slept, seen


def test_a_transient_error_is_retried_and_the_run_continues():
    runner, slept, seen = make_runner([
        FakeProviderError(503),
        httpx.ConnectError("connection reset"),
        '{"action": "forage"}',
    ])

    assert runner("system", "user") == '{"action": "forage"}'
    assert seen["n"] == 3
    assert runner.total_retries == 2
    assert slept == [1.0, 2.0]


def test_a_bad_request_is_not_retried():
    runner, slept, seen = make_runner([FakeProviderError(400)])

    with pytest.raises(FakeProviderError):
        runner("system", "user")
    assert seen["n"] == 1
    assert slept == []


def test_retries_stop_at_the_limit_and_the_last_error_is_raised():
    runner, slept, seen = make_runner([FakeProviderError(429)], max_retries=2)

    with pytest.raises(FakeProviderError):
        runner("system", "user")
    assert seen["n"] == 3
    assert len(slept) == 2


def test_retry_after_is_honoured_when_it_is_longer_than_the_backoff():
    runner, slept, seen = make_runner([
        FakeProviderError(429, headers=FakeHeaders({"retry-after": "7"})),
        "ok",
    ])

    assert runner("system", "user") == "ok"
    assert slept == [7.0]


def test_retry_after_is_capped_by_the_maximum_delay():
    runner, slept, _ = make_runner([
        FakeProviderError(429, headers=FakeHeaders({"retry-after": "600"})),
        "ok",
    ], retry_max_delay=30.0)

    assert runner("system", "user") == "ok"
    assert slept == [30.0]


def test_zero_retries_means_one_call():
    runner, slept, seen = make_runner([FakeProviderError(500), "ok"], max_retries=0)

    with pytest.raises(FakeProviderError):
        runner("system", "user")
    assert seen["n"] == 1
    assert slept == []


def test_only_busy_and_broken_connections_count_as_transient():
    assert is_transient(FakeProviderError(503))
    assert is_transient(FakeProviderError(429))
    assert is_transient(TimeoutError("read timed out"))
    assert is_transient(httpx.ReadTimeout("slow"))
    assert not is_transient(FakeProviderError(400))
    assert not is_transient(FakeProviderError(401))
    assert not is_transient(ValueError("OPENAI_API_KEY not set"))


def test_the_deadline_reaches_the_openai_client(monkeypatch):
    import sys
    import types

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(
                create=lambda **_: types.SimpleNamespace(
                    usage=types.SimpleNamespace(total_tokens=3),
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content="ok"))])))

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeClient
    monkeypatch.setitem(sys.modules, "openai", fake)

    runner = LLMRunner(model="gpt-4o", api_key="test-key", request_timeout=42.0)
    assert runner("system", "user") == "ok"
    assert captured["timeout"] == 42.0


class FakeBlock:
    def __init__(self, type_, text=None):
        self.type = type_
        if text is not None:
            self.text = text


def test_an_anthropic_reply_keeps_every_text_block_and_skips_the_rest(monkeypatch):
    import sys
    import types

    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            return types.SimpleNamespace(
                usage=types.SimpleNamespace(input_tokens=4, output_tokens=6),
                content=[
                    FakeBlock("thinking"),
                    FakeBlock("text", "part one "),
                    FakeBlock("tool_use"),
                    FakeBlock("text", "part two"),
                ],
            )

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.messages = FakeMessages()

    fake = types.ModuleType("anthropic")
    fake.Anthropic = FakeClient
    monkeypatch.setitem(sys.modules, "anthropic", fake)

    runner = LLMRunner(model="claude-sonnet-4", api_key="test-key", request_timeout=42.0)
    assert runner("system", "user") == "part one part two"
    assert runner.total_tokens == 10
    assert captured["timeout"] == 42.0
