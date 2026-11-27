import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sections = []

for folder in ["oneshot", "manual", "adk"]:
    for path in sorted((ROOT / folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))

        sections.append(
            f"{'=' * 70}\n"
            f"SYSTEM: {folder}\n"
            f"RUN: {path.stem}\n"
            f"QUERY: {data.get('goal')}\n"
            f"STOP: {data.get('stop_reason')}\n"
            f"LLM CALLS: {data.get('llm_calls')}\n"
            f"TOOL CALLS: {data.get('tool_calls')}\n"
            f"ANSWER:\n{data.get('final_answer')}\n"
            f"OBSERVATIONS:\n"
            f"{json.dumps(data.get('observations', data.get('tool_results', [])), ensure_ascii=False, indent=2)}\n"
        )

output = ROOT / "all_answers.txt"

output.write_text(
    "\n".join(sections),
    encoding="utf-8",
)

print(f"Saved {len(sections)} answers to {output}")
