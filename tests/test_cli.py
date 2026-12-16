"""CLI wiring tests. No network: the LLM runner is replaced with a mock."""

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
