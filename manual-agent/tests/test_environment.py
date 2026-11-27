import pytest

from agent.environment import (
    DEFECTS,
    lookup_defect,
    normalize_name,
)


def test_existing_defect():
    result = lookup_defect("scratch")
    assert result.startswith("scratch:")
    assert "Подряпина" in result


def test_unknown_defect():
    result = lookup_defect("quantum_erosion")
    assert result.startswith("NOT_FOUND")


@pytest.mark.parametrize(
    "name",
    [
        "coating_defect",
        "Coating Defect",
        " COATING-DEFECT ",
    ],
)
def test_normalization(name):
    assert normalize_name(name) == "coating_defect"
    assert lookup_defect(name).startswith("coating_defect:")


def test_environment_size():
    assert 5 <= len(DEFECTS) <= 10
