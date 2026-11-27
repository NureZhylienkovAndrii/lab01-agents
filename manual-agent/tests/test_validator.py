import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision
from agent.reasoning import parse_decision


def test_valid_lookup():
    validate_decision({
        "action": "lookup_defect",
        "arguments": {"name": "scratch"},
        "decision_summary": "Lookup required.",
    })


def test_valid_finish():
    validate_decision({
        "action": "finish",
        "arguments": {"answer": "Готово."},
        "decision_summary": "Goal reached.",
    })


def test_unknown_action():
    with pytest.raises(DecisionError, match="unknown action"):
        validate_decision({
            "action": "delete_files",
            "arguments": {},
            "decision_summary": "Invalid action.",
        })


def test_missing_argument():
    with pytest.raises(DecisionError, match="missing arguments"):
        validate_decision({
            "action": "lookup_defect",
            "arguments": {},
            "decision_summary": "Lookup required.",
        })


@pytest.mark.parametrize("value", [123, "", None])
def test_invalid_argument(value):
    with pytest.raises(DecisionError):
        validate_decision({
            "action": "lookup_defect",
            "arguments": {"name": value},
            "decision_summary": "Lookup required.",
        })


def test_invalid_json():
    with pytest.raises(DecisionError, match="invalid JSON"):
        parse_decision("not a JSON object")


def test_unexpected_argument():
    with pytest.raises(
        DecisionError,
        match="unexpected arguments",
    ):
        validate_decision({
            "action": "lookup_defect",
            "arguments": {
                "name": "scratch",
                "extra": "value",
            },
            "decision_summary": "Lookup required.",
        })


def test_missing_summary():
    with pytest.raises(DecisionError, match="decision_summary"):
        validate_decision({
            "action": "lookup_defect",
            "arguments": {"name": "scratch"},
        })
