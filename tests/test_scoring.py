"""Scoring guards: weights, out-of-range scores, empty summaries, result files."""

import json
import math

import pytest
from click.testing import CliRunner

from cab.benchmarks import BENCHMARKS
from cab.cli import main
from cab.core import (
    DEFAULT_WEIGHTS,
    BenchmarkCategory,
    BenchmarkResult,
    Difficulty,
    clamp_score,
    validate_weights,
)
from cab.runners import MockLLMRunner
from cab.scorer import aggregate_results, compare_models, results_filename, save_results


def _result(model="m", **scores):
    r = BenchmarkResult(
        benchmark_id="x.01",
        model=model,
        category=BenchmarkCategory.SURVIVAL,
        difficulty=Difficulty.BASIC,
        completed=True,
    )
    for k, v in scores.items():
        setattr(r, k, v)
    return r


@pytest.mark.parametrize(
    "value, expected",
    [(0.5, 0.5), (-0.2, 0.0), (1.7, 1.0), (float("nan"), 0.0), (None, 0.0), ("0.25", 0.25), ("bad", 0.0)],
)
def test_clamp_score(value, expected):
    assert clamp_score(value) == expected


def test_default_weights_unchanged():
    assert validate_weights(None) == DEFAULT_WEIGHTS
    r = _result(fitness=1, efficiency=1, emergence=1, robustness=1, fidelity=1)
    assert r.compute_cas() == pytest.approx(1.0)
    r = _result(fitness=1.0)
    assert r.compute_cas() == pytest.approx(0.30)


def test_out_of_range_dimension_cannot_push_cas_out_of_range():
    high = _result(fitness=5.0, efficiency=1, emergence=1, robustness=1, fidelity=1)
    assert high.compute_cas() == pytest.approx(1.0)
    low = _result(fitness=-3.0)
    assert low.compute_cas() == 0.0


def test_custom_weights_are_scaled_to_sum_to_one():
    w = validate_weights({"fitness": 2, "efficiency": 2, "emergence": 0, "robustness": 0, "fidelity": 0})
    assert w["fitness"] == pytest.approx(0.5)
    assert math.fsum(w.values()) == pytest.approx(1.0)
    r = _result(fitness=1.0, efficiency=0.0)
    assert r.compute_cas({"fitness": 2, "efficiency": 2, "emergence": 0, "robustness": 0, "fidelity": 0}) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "weights, message",
    [
        ({"fitness": 1}, "missing efficiency"),
        ({**DEFAULT_WEIGHTS, "speed": 0.1}, "unknown speed"),
        ({**DEFAULT_WEIGHTS, "fitness": -0.1}, ">= 0"),
        ({**DEFAULT_WEIGHTS, "fitness": float("inf")}, ">= 0"),
        ({**DEFAULT_WEIGHTS, "fitness": "lots"}, "not a number"),
        ({k: 0 for k in DEFAULT_WEIGHTS}, "greater than 0"),
    ],
)
def test_bad_weights_are_rejected(weights, message):
    with pytest.raises(ValueError, match=message):
        validate_weights(weights)


def test_benchmark_run_clamps_dimension_scores(monkeypatch):
    bench = BENCHMARKS["robustness.01_noise_recovery"]()
    monkeypatch.setattr(bench, "score_fitness", lambda state, env: 2.5)
    monkeypatch.setattr(bench, "score_efficiency", lambda state, env: -1.0)
    result = bench.run(MockLLMRunner(), "mock")
    assert result.fitness == 1.0
    assert result.efficiency == 0.0
    assert 0.0 <= result.cas <= 1.0


def test_empty_summary_has_the_usual_keys():
    summary = aggregate_results([])
    assert summary["count"] == 0
    assert summary["overall_cas"] == 0.0
    assert set(summary["dimensions"]) == set(DEFAULT_WEIGHTS) | {"cas"}
    # compare_models read summary["dimensions"] and crashed on an empty run.
    assert "empty" in compare_models({"empty": [], "full": [_result(fitness=1.0)]})


def test_results_filename_is_safe_everywhere():
    assert results_filename("gpt-4o", "20260101_120000") == "gpt-4o_20260101_120000.json"
    assert results_filename("ollama/llama3:8b", "T") == "ollama_llama3_8b_T.json"
    assert results_filename("..\\..\\x", "T") == "x_T.json"
    assert results_filename("///", "T") == "model_T.json"


def test_save_results_never_overwrites(tmp_path, monkeypatch):
    import cab.scorer as scorer

    class FrozenDatetime:
        @staticmethod
        def now():
            from datetime import datetime
            return datetime(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(scorer, "datetime", FrozenDatetime)
    first = save_results([_result(fitness=0.2)], "m", str(tmp_path))
    second = save_results([_result(fitness=0.9)], "m", str(tmp_path))
    assert first != second
    assert second.endswith("m_20260101_120000_2.json")
    assert json.loads(open(first).read())["benchmarks"][0]["scores"]["fitness"] == 0.2
    assert json.loads(open(second).read())["benchmarks"][0]["scores"]["fitness"] == 0.9


def test_compare_keeps_two_runs_of_the_same_model(tmp_path, monkeypatch):
    import cab.scorer as scorer

    seen = {}

    def fake_compare(result_sets, weights=None):
        seen.update(result_sets)
        return "table"

    monkeypatch.setattr(scorer, "compare_models", fake_compare)
    a = save_results([_result(fitness=0.2)], "same-model", str(tmp_path / "a"))
    b = save_results([_result(fitness=0.9)], "same-model", str(tmp_path / "b"))
    c = save_results([_result(fitness=0.5)], "other-model", str(tmp_path / "c"))
    out = CliRunner().invoke(main, ["compare", a, b, c])
    assert out.exit_code == 0, out.output
    assert sorted(seen) == sorted([f"same-model ({a})", f"same-model ({b})", "other-model"])
    assert seen[f"same-model ({a})"][0].fitness == 0.2
    assert seen[f"same-model ({b})"][0].fitness == 0.9
