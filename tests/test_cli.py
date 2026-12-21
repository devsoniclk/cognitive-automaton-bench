"""CLI wiring tests. No network: the LLM runner is replaced with a mock."""

import json

from click.testing import CliRunner

import cab.runners
from cab.cli import main
from cab.runners import MockLLMRunner


def _run_with_captured_runner(monkeypatch, tmp_path, model):
    captured = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return MockLLMRunner()

    monkeypatch.setattr(cab.runners, "LLMRunner", fake_runner)
    result = CliRunner().invoke(
        main,
        ["run", "--model", model, "--benchmark", "robustness.01_noise_recovery", "-o", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    return captured


def test_run_does_not_hand_openai_key_to_anthropic_model(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-key")

    captured = _run_with_captured_runner(monkeypatch, tmp_path, "claude-sonnet-4")

    # The runner resolves the key for the model's own provider.
    assert captured["api_key"] is None


def test_run_ignores_unrelated_base_url_env(monkeypatch, tmp_path):
    monkeypatch.setenv("XIAOMI_BASE_URL", "https://example.invalid/v1")

    captured = _run_with_captured_runner(monkeypatch, tmp_path, "gpt-4o")

    assert captured["base_url"] is None


def test_run_explicit_api_key_and_base_url_are_passed_through(monkeypatch, tmp_path):
    captured = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return MockLLMRunner()

    monkeypatch.setattr(cab.runners, "LLMRunner", fake_runner)
    result = CliRunner().invoke(
        main,
        [
            "run", "--model", "gpt-4o", "--benchmark", "robustness.01_noise_recovery",
            "--api-key", "sk-explicit", "--base-url", "https://api.example.invalid/v1",
            "-o", str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["api_key"] == "sk-explicit"
    assert captured["base_url"] == "https://api.example.invalid/v1"


def test_run_passes_retry_and_timeout_settings_to_the_runner(monkeypatch, tmp_path):
    captured = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return MockLLMRunner()

    monkeypatch.setattr(cab.runners, "LLMRunner", fake_runner)
    result = CliRunner().invoke(
        main,
        ["run", "--model", "gpt-4o", "--benchmark", "robustness.01_noise_recovery",
         "-o", str(tmp_path), "--max-retries", "5", "--timeout", "12.5"],
    )
    assert result.exit_code == 0, result.output
    assert captured["max_retries"] == 5
    assert captured["request_timeout"] == 12.5


def test_run_defaults_to_three_retries_and_a_two_minute_deadline(monkeypatch, tmp_path):
    captured = _run_with_captured_runner(monkeypatch, tmp_path, "gpt-4o")
    assert captured["max_retries"] == 3
    assert captured["request_timeout"] == 120.0


def test_mock_run_needs_no_key_and_labels_the_result(monkeypatch, tmp_path):
    """The offline path: no provider, no key, and the result says it was a mock."""

    def explode(**kwargs):
        raise AssertionError("a mock run must not build a provider runner")

    monkeypatch.setattr(cab.runners, "LLMRunner", explode)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    result = CliRunner().invoke(
        main,
        ["run", "--model", "gpt-4o", "--benchmark", "survival.01_resource_scarcity",
         "--mock", "-o", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output

    files = list(tmp_path.glob("mock-gpt-4o_*.json"))
    assert files, result.output
    data = json.loads(files[0].read_text())
    assert data["model"] == "mock-gpt-4o"
    assert "Mock run" in result.output
    assert "scripted" in result.output
