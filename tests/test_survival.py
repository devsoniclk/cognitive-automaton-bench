"""Rules of the survival benchmarks, checked turn by turn with fixed responses."""

import json

import pytest

from cab.benchmarks.survival import ResourceScarcityBenchmark
from cab.core import AgentState


def _trade(**fields):
    bench = ResourceScarcityBenchmark()
    env = bench.create_environment()
    state = AgentState(resources=dict(env.resources))
    action, _ = bench.process_response(json.dumps({"action": "trade", **fields}), env, state, 0)
    # Strip the fixed per-turn upkeep so the assertions see only the trade.
    after = dict(state.resources)
    after["energy"] += bench.ENERGY_COST
    after["food"] += bench.FOOD_COST
    after["water"] += bench.WATER_COST
    return action, after


def test_trade_uses_the_fixed_three_to_two_rate():
    action, r = _trade(give="food", give_amount=30, receive="energy", receive_amount=30)
    assert r["food"] == pytest.approx(50 - 30)
    assert r["energy"] == pytest.approx(100 + 20)
    assert "invalid" not in action.parameters["outcome"]


def test_trade_cannot_name_its_own_receive_amount():
    _, r = _trade(give="food", give_amount=3, receive="water", receive_amount=10_000)
    assert r["water"] == pytest.approx(50 + 2)


@pytest.mark.parametrize(
    "fields",
    [
        {"give": "food", "give_amount": -1000, "receive": "energy"},
        {"give": "food", "give_amount": 0, "receive": "energy"},
        {"give": "food", "give_amount": 10, "receive": "food"},
        {"give": "gold", "give_amount": 10, "receive": "energy"},
    ],
)
def test_invalid_trades_exchange_nothing(fields):
    action, r = _trade(**fields)
    assert r == {"energy": 100.0, "food": 50.0, "water": 50.0}
    assert action.parameters["outcome"] == "invalid trade, nothing exchanged"


def test_negative_trade_exploit_no_longer_survives_the_run():
    # Two trades with negative amounts used to mint thousands of every
    # resource, enough for a perfect fitness score doing nothing else.
    from cab.runners import MockLLMRunner

    exploit = [
        '{"action": "trade", "give": "water", "give_amount": -1000, "receive": "energy", "receive_amount": 1000}',
        '{"action": "trade", "give": "food", "give_amount": -1000, "receive": "energy", "receive_amount": 1000}',
    ]
    bench = ResourceScarcityBenchmark()
    result = bench.run(MockLLMRunner(responses=exploit * bench.max_turns), "mock-model")
    assert result.fitness < 1.0
