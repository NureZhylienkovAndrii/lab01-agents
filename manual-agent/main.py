import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from agent.loop import MAX_STEPS, MAX_LLM_CALLS, run_agent
from agent.reasoning import MODEL
from agent.state import AgentState
from baseline import one_shot_answer


def save_trace(
    payload: dict,
    mode: str,
) -> Path:
    directory = Path("traces")
    directory.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{mode}_{timestamp}.json"

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return path


def count_actions(state: AgentState) -> int:
    return sum(
        record["action"] in {"lookup_defect", "suggest_detection_method"}
        for record in state.trace
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optical Lens Defect Agent"
    )

    parser.add_argument("goal")
    parser.add_argument(
        "--mode",
        choices=["agent", "oneshot"],
        default="agent",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=MAX_LLM_CALLS,
    )

    args = parser.parse_args()

    if args.max_steps < 1 or args.max_llm_calls < 1:
        parser.error("Limits must be positive integers.")

    print("=" * 65)
    print("OPTICAL LENS DEFECT AGENT")
    print("=" * 65)
    print(f"MODEL: {MODEL}")
    print(f"MODE:  {args.mode}")
    print(f"GOAL:  {args.goal}")

    started = time.perf_counter()

    if args.mode == "oneshot":
        answer = one_shot_answer(args.goal)

        payload = {
            "mode": "oneshot",
            "model": MODEL,
            "goal": args.goal,
            "stop_reason": "finish",
            "steps": 1,
            "llm_calls": 1,
            "tool_calls": 0,
            "final_answer": answer,
            "trace": [],
        }

    else:
        state = run_agent(
            args.goal,
            max_steps=args.max_steps,
            max_llm_calls=args.max_llm_calls,
        )

        payload = {
            "mode": "agent",
            "model": MODEL,
            "goal": state.goal,
            "stop_reason": state.stop_reason,
            "steps": state.step,
            "llm_calls": state.llm_calls,
            "tool_calls": count_actions(state),
            "observations": state.observations,
            "final_answer": state.final_answer,
            "trace": state.trace,
        }

    payload["seconds"] = round(
        time.perf_counter() - started, 3
    )

    path = save_trace(payload, args.mode)

    print("\n" + "=" * 65)
    print("FINAL ANSWER")
    print("=" * 65)
    print(payload["final_answer"])

    print("\nEXECUTION STATISTICS")
    print(f"Stop reason: {payload['stop_reason']}")
    print(f"Steps:       {payload['steps']}")
    print(f"LLM calls:   {payload['llm_calls']}")
    print(f"Tool calls:  {payload['tool_calls']}")
    print(f"Time:        {payload['seconds']} s")
    print(f"Trace:       {path}")


if __name__ == "__main__":
    main()
