# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest

from app.agent import root_agent
from app.environment import DEFECTS, lookup_defect


def test_existing_defect() -> None:
    result = lookup_defect("scratch")
    assert result.startswith("scratch:")
    assert not result.startswith("NOT_FOUND")


def test_unknown_defect() -> None:
    result = lookup_defect("quantum_erosion")
    assert result.startswith("NOT_FOUND")


@pytest.mark.parametrize(
    "name",
    ["coating_defect", "Coating Defect", " COATING-DEFECT "],
)
def test_normalization(name: str) -> None:
    assert lookup_defect(name) == lookup_defect("coating_defect")


def test_environment_size() -> None:
    assert len(DEFECTS) == 8


def test_tool_registration() -> None:
    assert lookup_defect in root_agent.tools
