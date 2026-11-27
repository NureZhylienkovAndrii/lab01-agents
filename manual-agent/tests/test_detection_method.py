import pytest

from agent.environment import (
    DEFECTS,
    DETECTION_METHODS,
    suggest_detection_method,
)
from agent.errors import DecisionError
from agent.loop import run_agent
from agent.validator import validate_decision
from main import count_actions


@pytest.mark.parametrize("name", list(DEFECTS))
def test_existing_detection_method(name):
    result = suggest_detection_method(name)

    assert result.startswith(f"{name}:")
    assert DETECTION_METHODS[name] in result


def test_matching_identifiers():
    assert DEFECTS.keys() == DETECTION_METHODS.keys()


def test_unknown_detection_method():
    result = suggest_detection_method("quantum_erosion")

    assert result.startswith("NOT_FOUND")


def test_detection_method_normalization():
    assert suggest_detection_method(
        " Coating Defect "
    ) == suggest_detection_method("coating_defect")


def test_valid_detection_action():
    validate_decision({
        "action": "suggest_detection_method",
        "arguments": {"name": "scratch"},
        "decision_summary": "Get inspection method.",
    })


def test_invalid_detection_action():
    with pytest.raises(DecisionError):
        validate_decision({
            "action": "suggest_detection_method",
            "arguments": {"name": ""},
            "decision_summary": "Get inspection method.",
        })


def test_two_tool_agent_loop():
    decisions = iter([
        {
            "action": "lookup_defect",
            "arguments": {"name": "scratch"},
            "decision_summary": "Get defect description.",
        },
        {
            "action": "suggest_detection_method",
            "arguments": {"name": "scratch"},
            "decision_summary": "Get inspection method.",
        },
        {
            "action": "finish",
            "arguments": {"answer": "Combined answer."},
            "decision_summary": "Finish.",
        },
    ])

    def mock_decide(goal, observations, step, max_steps):
        return next(decisions)

    state = run_agent(
        "Describe scratch and its detection method.",
        decide=mock_decide,
    )

    assert state.finished
    assert state.stop_reason == "finish"
    assert state.step == 3
    assert state.llm_calls == 3
    assert count_actions(state) == 2
    assert len(state.observations) == 2

    assert [record["action"] for record in state.trace] == [
        "lookup_defect",
        "suggest_detection_method",
        "finish",
    ]

    assert DETECTION_METHODS["scratch"] in state.observations[1]
