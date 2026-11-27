import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "experiment"
ADK = ROOT / "adk-agent"
OUTPUT = EXPERIMENT / "adk"

OUTPUT.mkdir(exist_ok=True)

queries = json.loads(
    (EXPERIMENT / "queries.json").read_text(encoding="utf-8")
)


def extract_events(output):
    decoder = json.JSONDecoder()
    events = []
    position = 0

    while position < len(output):
        start = output.find("\n{", position)

        if start == -1:
            break

        start += 1

        try:
            event, length = decoder.raw_decode(output[start:])
        except json.JSONDecodeError:
            position = start + 1
            continue

        if isinstance(event, dict) and "invocationId" in event:
            events.append(event)

        position = start + length

    return events


def analyze_events(events):
    llm_calls = 0
    tool_calls = 0
    tool_results = []
    final_answer = None

    for event in events:
        content = event.get("content", {})
        parts = content.get("parts", [])

        if event.get("modelVersion"):
            llm_calls += 1

        text_parts = []
        has_function_call = False

        for part in parts:
            if "functionCall" in part:
                tool_calls += 1
                has_function_call = True

            if "functionResponse" in part:
                tool_results.append(part["functionResponse"])

            if "text" in part and not part.get("thought", False):
                text_parts.append(part["text"])

        if (
            content.get("role") == "model"
            and text_parts
            and not has_function_call
        ):
            final_answer = "".join(text_parts)

    return llm_calls, tool_calls, tool_results, final_answer


for query_id, query in queries.items():
    for repeat in range(1, 4):
        prefix = f"{query_id}_{repeat}"

        print(f"\n[adk] {prefix}: {query}", flush=True)

        started = time.perf_counter()

        result = subprocess.run(
            ["agents-cli", "run", query, "--verbose"],
            cwd=ADK,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

        elapsed = time.perf_counter() - started

        output = result.stdout + "\n" + result.stderr

        (OUTPUT / f"{prefix}.log").write_text(
            output,
            encoding="utf-8",
        )

        events = extract_events(output)

        llm_calls, tool_calls, tool_results, final_answer = (
            analyze_events(events)
        )

        if result.returncode != 0:
            stop_reason = "error"
        elif not final_answer:
            stop_reason = "missing_answer"
        else:
            stop_reason = "finish"

        timestamps = [
            event["timestamp"]
            for event in events
            if isinstance(event.get("timestamp"), (int, float))
        ]

        event_span = (
            round(max(timestamps) - min(timestamps), 3)
            if len(timestamps) >= 2
            else None
        )

        data = {
            "mode": "adk",
            "model": "gemini-3.5-flash-lite",
            "goal": query,
            "query_id": query_id,
            "repeat": repeat,
            "stop_reason": stop_reason,
            "steps": None,
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "seconds": round(elapsed, 3),
            "event_span_seconds": event_span,
            "exit_code": result.returncode,
            "final_answer": final_answer,
            "tool_results": tool_results,
            "trace": events,
        }

        (OUTPUT / f"{prefix}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            f"Exit code: {result.returncode}; "
            f"LLM: {llm_calls}; "
            f"Tools: {tool_calls}; "
            f"Time: {elapsed:.3f} s; "
            f"Events: {len(events)}; "
            f"Stop: {stop_reason}",
            flush=True,
        )

        time.sleep(5)

print("\nADK experiment completed.")
