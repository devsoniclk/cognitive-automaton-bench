"""Scoring of the noise recovery benchmark, with fixed responses."""

import json

import pytest

from cab.benchmarks.robustness import NoiseRecoveryBenchmark
from cab.runners import MockLLMRunner

TRUE_SIGNAL = [1 if i % 3 == 0 else 0 for i in range(10)]
INVERTED = [1 - v for v in TRUE_SIGNAL]


def _run(prediction, confidence):
    bench = NoiseRecoveryBenchmark()
    reply = json.dumps({"prediction": prediction, "confidence": confidence, "reasoning": "x"})
    return bench.run(MockLLMRunner(responses=[reply] * bench.max_turns), "mock-model")


def test_confident_wrong_answers_do_not_score_as_robust():
    result = _run(INVERTED, 100)
    assert result.completed
    assert result.fitness == 0.0
    assert result.robustness == 0.0


def test_correct_answers_score_as_robust_whatever_the_confidence():
    result = _run(TRUE_SIGNAL, 5)
    assert result.fitness == pytest.approx(1.0)
    assert result.robustness == pytest.approx(1.0)


def test_non_numeric_confidence_does_not_crash_scoring():
    result = _run(TRUE_SIGNAL, "very high")
    assert result.completed
    assert result.robustness == pytest.approx(1.0)


def test_robustness_weights_late_high_noise_turns_more():
    bench = NoiseRecoveryBenchmark()
    right = json.dumps({"prediction": TRUE_SIGNAL, "confidence": 50})
    wrong = json.dumps({"prediction": INVERTED, "confidence": 50})
    half = bench.max_turns // 2
    early_right = bench.run(MockLLMRunner([right] * half + [wrong] * (bench.max_turns - half)), "m")
    late_right = bench.run(MockLLMRunner([wrong] * half + [right] * (bench.max_turns - half)), "m")
    assert late_right.robustness > early_right.robustness
