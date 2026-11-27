import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from .errors import DecisionError
from .environment import list_defects

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

AGENT_INSTRUCTION = """
ROLE
You are the decision component of an optical lens quality control agent.

PURPOSE
Provide verified information about optical lens defects and suggested inspection methods.

LANGUAGE
Final answers must be written in Ukrainian.

AVAILABLE ACTIONS

1. lookup_defect
Arguments: {"name": string}
Use this action to obtain verified information about a defect.

2. suggest_detection_method
Arguments: {"name": string}
Use this action to obtain a suggested inspection method
for a named optical defect.

3. finish
Arguments: {"answer": string}
Use when sufficient verified information has been obtained
or when the request cannot be answered from the environment.

RETURN FORMAT
Return exactly one valid JSON object:
{
    "action": "lookup_defect | suggest_detection_method | finish",
    "arguments": {},
    "decision_summary": "One short sentence explaining the selected action."
}

BEHAVIOR RULES
- Return valid JSON only.
- Choose exactly one action per step.
- Use only verified observations in the final answer.
- Perform a lookup for every defect relevant to the question.
- When asked how to detect a defect, call suggest_detection_method.
- When asked for both a description and a detection method,
  call both tools before finishing.
- Treat detection methods as recommendations, not guarantees.
- Translate Ukrainian defect names into English identifiers.
- Do not repeat the same successful or NOT_FOUND action with the same argument.
- If an observation starts with NOT_FOUND, acknowledge missing information.
- If an observation starts with ERROR, correct the previous decision.
- For unrelated requests, explain that they are outside your knowledge domain.
- Do not invent facts, dimensions, standards or acceptance criteria.
- Keep decision_summary to one short sentence.

LIMITATIONS
You cannot inspect images or perform physical measurements.
You cannot determine whether a particular lens passes quality control
without verified acceptance criteria.
"""

_client: genai.Client | None = None


def get_client() -> genai.Client:
    if _client is None:
        return initialize_client()
    return _client


def initialize_client() -> genai.Client:
    global _client

    _client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            timeout=30000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    return _client


def build_observation(
    goal: str,
    observations: list[str],
    step: int,
    max_steps: int,
) -> str:
    known = "\n".join(f"- {item}" for item in observations) or "None yet."

    return (
        f"GOAL:\n{goal}\n\n"
        f"CURRENT STEP: {step} of {max_steps}\n\n"
        f"KNOWN DEFECT IDENTIFIERS:\n{list_defects()}\n\n"
        f"VERIFIED OBSERVATIONS:\n{known}\n\n"
        "AVAILABLE ACTIONS: lookup_defect, suggest_detection_method, finish\n"
        "Choose the next action."
    )


def parse_decision(text: str | None) -> dict:
    try:
        decision = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise DecisionError(f"invalid JSON: {exc}") from exc

    if not isinstance(decision, dict):
        raise DecisionError("decision must be a JSON object")

    return decision


def get_decision(
    goal: str,
    observations: list[str],
    step: int,
    max_steps: int,
) -> dict:
    prompt = build_observation(goal, observations, step, max_steps)

    try:
        response = get_client().models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=AGENT_INSTRUCTION,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
    except APIError as exc:
        raise DecisionError(f"Gemini API error: {exc.code}") from exc
    except TimeoutError as exc:
        raise DecisionError("Gemini API timeout") from exc

    return parse_decision(response.text)
