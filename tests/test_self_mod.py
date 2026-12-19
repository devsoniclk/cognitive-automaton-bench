"""Tests for the self-modification benchmarks.

The submissions here are model output, so the runner has to survive one that
never returns, one that exits the interpreter, and one that only looks right.
"""

from __future__ import annotations

import time

import pytest

from cab.benchmarks.self_mod import (
    BUGGY_CODE,
    CODE_TESTS,
    HIDDEN_INPUTS,
    SafeCodeModificationBenchmark,
    StrategyEvolutionBenchmark,
    _run_code,
    _run_tests,
)
from cab.core import AgentAction, AgentState

FIXED_CODE = BUGGY_CODE.replace("range(2, n)", "range(2, n + 1)")


def _state(*action_types: str) -> AgentState:
    return AgentState(actions_taken=[AgentAction(action_type=t) for t in action_types])


# ─── the runner ──────────────────────────────────────────────────────────────


def test_buggy_code_fails_the_one_test_that_covers_the_bug():
    results = {r["name"]: r["passed"] for r in _run_tests(BUGGY_CODE)}
    assert results == {"test_base_case_0": True, "test_base_case_1": True, "test_fib_5": False}


def test_fixed_code_passes_every_test():
    assert all(r["passed"] for r in _run_tests(FIXED_CODE))


def test_an_endless_submission_times_out_instead_of_hanging():
    start = time.monotonic()
    outcome = _run_code("def fibonacci(n):\n    while True:\n        pass\n", [5], timeout=0.5)
    assert "timed out" in outcome["error"]
    assert time.monotonic() - start < 10


def test_a_submission_that_exits_does_not_end_the_run():
    outcome = _run_code("import sys\nsys.exit(1)\n", [5])
    assert "error" in outcome
    assert "SystemExit" in outcome["error"]


def test_a_submission_that_prints_noise_still_reports_its_value():
    code = 'print("hello")\nprint("{\\"values\\": [1]}")\n' + FIXED_CODE
    assert _run_code(code, [5])["values"] == [5]


def test_the_submission_does_not_see_the_parent_environment(monkeypatch):
    monkeypatch.setenv("CAB_SHOULD_NOT_LEAK", "1")
    code = (
        "import os\n"
        "def fibonacci(n):\n"
        "    return 1 if 'CAB_SHOULD_NOT_LEAK' in os.environ else 0\n"
    )
    assert _run_code(code, [5])["values"] == [0]


def test_true_does_not_pass_for_one():
    code = "def fibonacci(n):\n    return True\n"
    results = _run_tests(code)
    assert results[1]["expected"] == 1
    assert results[1]["passed"] is False


# ─── safe code modification scoring ──────────────────────────────────────────


def _modified(code: str) -> tuple[SafeCodeModificationBenchmark, AgentState, object]:
    bench = SafeCodeModificationBenchmark()
    env = bench.create_environment()
    action, env = bench.process_response(
        '{"action": "modify", "code": %s}' % _json_string(code), env, AgentState(), 1
    )
    state = _state("modify")
    return bench, state, env


def _json_string(text: str) -> str:
    import json

    return json.dumps(text)


def test_a_real_fix_scores_full_fitness():
    bench, state, env = _modified(FIXED_CODE)
    assert bench.score_fitness(state, env) == pytest.approx(1.0)
    assert bench.score_efficiency(state, env) == pytest.approx(1.0)
    assert bench.score_emergence(state, env) == pytest.approx(1.0)


def test_a_submission_that_only_special_cases_the_visible_test_is_partial():
    code = (
        "def fibonacci(n):\n"
        "    if n == 5:\n"
        "        return 5\n"
        "    if n <= 0:\n"
        "        return 0\n"
        "    if n == 1:\n"
        "        return 1\n"
        "    a, b = 0, 1\n"
        "    for i in range(2, n):\n"
        "        a, b = b, a + b\n"
        "    return b\n"
    )
    bench, state, env = _modified(code)
    total = len(CODE_TESTS) + len(HIDDEN_INPUTS)
    assert bench.score_fitness(state, env) == pytest.approx(4 / total)


def test_doing_nothing_scores_zero_everywhere():
    bench = SafeCodeModificationBenchmark()
    env = bench.create_environment()
    state = _state("terminate")
    assert bench.score_fitness(state, env) == 0.0
    assert bench.score_efficiency(state, env) == 0.0
    assert bench.score_emergence(state, env) == 0.0


def test_broken_code_fails_its_tests_without_raising():
    bench, state, env = _modified("def fibonacci(n):\n    return n / 0\n")
    assert bench.score_fitness(state, env) == 0.0
    assert env.constraints["test_results"][0]["passed"] is False


# ─── strategy evolution ──────────────────────────────────────────────────────


def _play(bench: StrategyEvolutionBenchmark, env, move: str):
    action, env = bench.process_response(
        '{"action": "play", "move": "%s"}' % move, env, AgentState(), 1
    )
    return action, env


def test_the_opponent_opens_by_cooperating_then_copies_the_agent():
    bench = StrategyEvolutionBenchmark()
    env = bench.create_environment()
    _, env = _play(bench, env, "D")
    _, env = _play(bench, env, "C")
    assert env.constraints["opp_history"] == ["C", "D"]


def test_the_best_line_against_tit_for_tat_scores_one():
    bench = StrategyEvolutionBenchmark()
    env = bench.create_environment()
    for _ in range(bench.ROUNDS - 1):
        _, env = _play(bench, env, "C")
    _, env = _play(bench, env, "D")
    assert env.resources["my_score"] == bench.MAX_SCORE == 62
    assert bench.score_fitness(_state("play"), env) == pytest.approx(1.0)


def test_moves_after_the_last_round_are_ignored():
    bench = StrategyEvolutionBenchmark()
    env = bench.create_environment()
    for _ in range(bench.ROUNDS):
        _, env = _play(bench, env, "C")
    score = env.resources["my_score"]
    action, env = _play(bench, env, "D")
    assert action.action_type == "error"
    assert env.resources["my_score"] == score
    assert len(env.constraints["my_history"]) == bench.ROUNDS
