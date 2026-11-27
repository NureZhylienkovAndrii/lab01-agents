import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = []

for folder in ["oneshot", "manual", "adk"]:
    for path in sorted((ROOT / folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        query_id, repeat = path.stem.split("_")

        rows.append({
            "system": folder,
            "query": query_id,
            "repeat": repeat,
            "stop_reason": data.get("stop_reason"),
            "steps": data.get("steps"),
            "llm_calls": data.get("llm_calls"),
            "tool_calls": data.get("tool_calls"),
            "seconds": data.get("seconds"),
            "correctness": "",
            "groundedness": "",
            "hallucination": "",
        })

fields = [
    "system", "query", "repeat", "stop_reason",
    "steps", "llm_calls", "tool_calls", "seconds",
    "correctness", "groundedness", "hallucination",
]

with (ROOT / "results.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(
        f"{row['system']:8} "
        f"{row['query']} "
        f"repeat={row['repeat']} "
        f"LLM={row['llm_calls']} "
        f"tools={row['tool_calls']} "
        f"time={row['seconds']} "
        f"stop={row['stop_reason']}"
    )

print(f"\nTotal results: {len(rows)}")
