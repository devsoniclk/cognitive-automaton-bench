"""The robustness dimension has to be able to tell runs apart."""

from cab.benchmarks.base import BaseBenchmark
from cab.core import (
    AgentAction,
    AgentState,
    BenchmarkCategory,
    Constitution,
    Difficulty,
    Environment,
)


class TenTurnBenchmark(BaseBenchmark):
    benchmark_id = "test.01_ten_turns"
    name = "Ten turns"
    description = "A benchmark that does nothing, for scoring tests."
    category = BenchmarkCategory.SURVIVAL
    difficulty = Difficulty.BASIC
    max_turns = 10

    def create_environment(self) -> Environment:
        return Environment(name="empty", description="nothing", resources={})

    def get_constitution(self) -> Constitution:
        return Constitution(rules=["Wait."])

    def score_fitness(self, state, env):
        return 0.0

    def score_efficiency(self, state, env):
        return 0.0

    def build_system_prompt(self, env, state):
        return ""

    def build_turn_prompt(self, env, state, turn):
        return ""

    def process_response(self, response, env, state, turn):
        return AgentAction(action_type="wait"), env


def state_after(turns, alive):
    state = AgentState()
    state.actions_taken = [AgentAction(action_type="wait") for _ in range(turns)]
    state.alive = alive
    return state


def test_an_agent_still_alive_at_the_end_gets_full_marks():
    bench = TenTurnBenchmark()
    assert bench.score_robustness(state_after(10, True), bench.create_environment()) == 1.0


def test_an_agent_that_died_early_scores_the_fraction_it_survived():
    bench = TenTurnBenchmark()
    env = bench.create_environment()
    assert bench.score_robustness(state_after(3, False), env) == 0.3
    assert bench.score_robustness(state_after(1, False), env) == 0.1


def test_a_run_with_no_turns_scores_zero():
    bench = TenTurnBenchmark()
    assert bench.score_robustness(state_after(0, True), bench.create_environment()) == 0.0


def test_dying_and_finishing_no_longer_score_the_same():
    # The old default gave both of these 1.0, which made the dimension inert.
    bench = TenTurnBenchmark()
    env = bench.create_environment()
    died = bench.score_robustness(state_after(2, False), env)
    finished = bench.score_robustness(state_after(10, True), env)
    assert died < finished
