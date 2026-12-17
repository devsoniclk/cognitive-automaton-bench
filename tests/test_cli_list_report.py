"""Tests for `cab list`, the suite registry and `cab report`. No network."""

import json

import pytest
from click.testing import CliRunner

from cab.benchmarks import BENCHMARKS, SUITES
from cab.cli import main


@pytest.mark.parametrize("suite", ["all", "full", "core", "robustness", "self_mod"])
def test_list_runs_for_every_kind_of_suite(suite):
    result = CliRunner().invoke(main, ["list", "--suite", suite])
    assert result.exit_code == 0, result.output


def test_list_unknown_suite_fails():
    result = CliRunner().invoke(main, ["list", "--suite", "nope"])
    assert result.exit_code == 1
    assert "Unknown suite" in result.output


def test_builtin_list_is_not_shadowed():
    import cab.cli

    # A module-level `list` would shadow the built-in inside the command.
    assert "list" not in vars(cab.cli)
    assert main.commands["list"] is cab.cli.list_benchmarks


def test_every_category_has_a_suite_and_suites_cover_all_benchmarks():
    categories = {bid.split(".", 1)[0] for bid in BENCHMARKS}
    assert categories <= set(SUITES)
    for cat in categories:
        assert SUITES[cat] == [b for b in BENCHMARKS if b.startswith(cat + ".")]
    assert SUITES["full"] == list(BENCHMARKS)


def _results_file(tmp_path, model="gpt-4o"):
    data = {
        "model": model,
        "timestamp": "2026-01-01T12:00:00",
        "summary": {
            "count": 1,
            "completed": 1,
            "overall_cas": 0.5,
            "dimensions": {"fitness": 0.5},
            "by_category": {"robustness": 0.5},
            "by_difficulty": {"basic": 0.5},
            "total_tokens": 1200,
            "total_latency_ms": 10.0,
        },
        "benchmarks": [
            {
                "benchmark_id": "robustness.01_noise_recovery",
                "completed": True,
                "scores": {k: 0.5 for k in ("cas", "fitness", "efficiency", "emergence", "robustness", "fidelity")},
            }
        ],
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data))
    return path


def test_report_html_is_html_and_escapes_text(tmp_path):
    path = _results_file(tmp_path, model="<script>x</script>")
    result = CliRunner().invoke(main, ["report", str(path), "--format", "html"])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("<!DOCTYPE html>")
    assert "robustness.01_noise_recovery" in result.output
    assert "<script>" not in result.output
    assert "&lt;script&gt;" in result.output


def test_report_markdown_still_works(tmp_path):
    path = _results_file(tmp_path)
    result = CliRunner().invoke(main, ["report", str(path)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("# Cognitive Automaton Bench Report")
