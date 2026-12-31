"""Offline unit tests for core.py edge cases (no PySide6, no network required)."""
import pytest

import core


@pytest.mark.parametrize("expr, expected", [
    ("1 / 0", "Error: Division by zero is not allowed."),
    ("2 ** 101", "Sorry, I could not calculate that expression."),
    ("1 + * 2", "Sorry, I could not calculate that expression."),
    ("-5 + 3", "The answer is -2."),
    ("+7", "The answer is 7."),
    ("2 ** 3", "The answer is 8."),
    ("(10 - 4) * 3", "The answer is 18."),
    ("import os", "Sorry, I could not calculate that expression."),
    ("5 % 2", "The answer is 1."),
    ("1 << 2", "Sorry, I could not calculate that expression."),
])
def test_calculate_edge_cases(expr, expected):
    assert core.calculate(expr) == expected


@pytest.mark.parametrize("text, expected", [
    ("", False),
    ("   ", False),
    ("what time is it", True),
    ("What is the date today?", True),
    ("Tell me a joke about time travel", False),
    ("current time please", True),
])
def test_is_time_question_boundaries(text, expected):
    assert core.is_time_question(text) is expected


def test_build_messages_empty_and_limit_edges():
    assert core.build_messages("SYS", []) == [{"role": "system", "content": "SYS"}]

    history = [
        {"role": "user", "content": "m1"},
        {"role": "assistant", "content": "err", "is_error": True},
        {"role": "user", "content": "m2"},
        {"role": "assistant", "content": "m3"},
    ]
    assert core.build_messages("SYS", history, limit=1) == [
        {"role": "system", "content": "SYS"},
        {"role": "assistant", "content": "m3"},
    ]
    res_lim2 = core.build_messages("SYS", history, limit=2)
    assert [m["content"] for m in res_lim2[1:]] == ["m2", "m3"]


@pytest.mark.parametrize("payload", [
    None,
    [],
    "string",
    {},
    {"message": None},
    {"message": "not a dict"},
    {"message": {}},
    {"message": {"content": 123}},
    {"message": {"content": None}},
])
def test_ollama_answer_rejects_malformed_payloads(payload):
    with pytest.raises(core.InvalidOllamaResponse):
        core.ollama_answer(payload)


def test_ollama_answer_strips_valid_content():
    assert core.ollama_answer({"message": {"content": "  hello  "}}) == "hello"
