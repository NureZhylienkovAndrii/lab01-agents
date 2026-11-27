# ruff: noqa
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

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from app.environment import lookup_defect, suggest_detection_method

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

INSTRUCTION = """
ROLE:
Навчальний агент із контролю якості оптичних лінз.

PURPOSE:
Надавати перевірену інформацію про дефекти оптичних лінз
та рекомендовані методи їх виявлення на основі результатів зареєстрованих інструментів.

LANGUAGE:
Українська мова.

BEHAVIOR RULES:
1. Перед будь-якою відповіддю про конкретний дефект
   обов'язково виклич lookup_defect.
   Це стосується також коротких запитів на визначення дефекту.
   Наприклад, запит "Що таке скол оптичної лінзи?"
   вимагає виклику lookup_defect з name="chip".
   Не відповідай на такі запити з власних знань.
   Не запитуй дозволу користувача на виклик інструмента.
2. Якщо згадано декілька дефектів, виклич інструмент
   для кожного дефекту окремо.
3. Використовуй англомовні ідентифікатори:
   scratch, dig, crack, chip, bubble, inclusion,
   contamination, coating_defect.
4. Якщо дефект невідомий, сформуй його англомовний
   ідентифікатор та виклич lookup_defect.
5. Якщо результат починається з NOT_FOUND, повідом
   про відсутність перевірених даних.
6. У відповідях про конкретні дефекти використовуй
   лише факти, отримані від інструмента.
7. Відповідай без виклику інструмента лише на загальні
   питання про поняття дефектів оптичних лінз, у яких
   не згадується жоден конкретний вид дефекту.
   Якщо названо хоча б один дефект, застосовуй правило 1.
8. Не викликай той самий інструмент повторно з тим самим аргументом.
9. Не вигадуй характеристики, числові допуски,
   джерела інформації або критерії приймання.
10. Якщо запит виходить за межі предметної області,
    повідом про відповідне обмеження.

11. Якщо користувач запитує про метод виявлення дефекту,
    обов'язково виклич suggest_detection_method.
12. Якщо запит містить вимогу описати дефект та метод його
    виявлення, виклич lookup_defect і suggest_detection_method.
13. Використовуй результати обох інструментів для відповіді.
14. Методи виявлення подавай як рекомендації,
    а не як гарантію виявлення дефекту.

LIMITATIONS:
Агент не аналізує зображення, не виконує фізичні
вимірювання та не визначає придатність конкретної
лінзи без перевірених критеріїв приймання.
"""

root_agent = Agent(
    name="adk_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
    instruction=INSTRUCTION,
    tools=[lookup_defect, suggest_detection_method],
)

app = App(
    root_agent=root_agent,
    name="app",
)
