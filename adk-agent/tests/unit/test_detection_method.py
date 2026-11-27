import pytest

from app.agent import root_agent
from app.environment import (
    DEFECTS,
    DETECTION_METHODS,
    lookup_defect,
    suggest_detection_method,
)


@pytest.mark.parametrize("name", list(DEFECTS))
def test_existing_detection_method(name):
    result = suggest_detection_method(name)

    assert result.startswith(f"{name}:")
    assert DETECTION_METHODS[name] in result


def test_matching_identifiers():
    assert DEFECTS.keys() == DETECTION_METHODS.keys()


def test_unknown_detection_method():
    assert suggest_detection_method("quantum_erosion").startswith("NOT_FOUND")


def test_detection_method_normalization():
    assert suggest_detection_method(" Coating Defect ") == suggest_detection_method(
        "coating_defect"
    )


def test_both_tools_registered():
    assert lookup_defect in root_agent.tools
    assert suggest_detection_method in root_agent.tools
