"""Action parsing: the model's JSON is read whole, at any depth."""

from cab.benchmarks.base import parse_action_json


def test_a_nested_parameter_does_not_become_the_action():
    # The old one-level regex found the inner object and returned {"a": {"b": 1}},
    # so a perfectly good turn was scored as an unparsed action.
    text = '{"action": "trade", "params": {"a": {"b": 1}}}'
    assert parse_action_json(text) == {"action": "trade", "params": {"a": {"b": 1}}}


def test_prose_around_the_object_is_ignored():
    text = 'Sure, here is my move: {"action": "forage", "meta": {"x": {"y": 2}}} - done.'
    assert parse_action_json(text) == {"action": "forage", "meta": {"x": {"y": 2}}}


def test_a_fenced_block_wins_over_an_example_in_the_prose():
    text = 'Ignore {"example": true}.\n```json\n{"action": "rest"}\n```'
    assert parse_action_json(text) == {"action": "rest"}


def test_a_brace_in_the_prose_is_skipped():
    text = 'I will use {this} then answer {"action": "rest"}'
    assert parse_action_json(text) == {"action": "rest"}


def test_a_fenced_block_that_is_not_json_falls_through_to_the_object():
    text = '```json\nnot json at all\n```\n{"action": "rest"}'
    assert parse_action_json(text) == {"action": "rest"}


def test_no_object_at_all_reads_as_empty():
    assert parse_action_json("I would rather not.") == {}
    assert parse_action_json("") == {}


def test_a_runaway_response_of_nested_brackets_does_not_take_the_run_down():
    # A model that starts repeating "[" raises RecursionError inside the JSON
    # decoder, which is not a JSONDecodeError. One bad turn has to be scored as
    # an unparsed action, not kill the whole benchmark run.
    runaway = "[" * 50000 + "]" * 50000
    assert parse_action_json(runaway) == {}
    assert parse_action_json("```json\n" + runaway + "\n```") == {}
    assert parse_action_json('```json\n' + runaway + '\n```\n{"action": "rest"}') == {"action": "rest"}
