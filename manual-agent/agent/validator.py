from .errors import DecisionError

ALLOWED_ACTIONS: dict[str, set[str]] = {
    "lookup_defect": {"name"},
    "suggest_detection_method": {"name"},
    "finish": {"answer"},
}


def validate_decision(decision: dict) -> None:
    if not isinstance(decision, dict):
        raise DecisionError("decision must be a JSON object")

    action = decision.get("action")

    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise DecisionError(f"unknown action: {action!r}")

    arguments = decision.get("arguments")

    if not isinstance(arguments, dict):
        raise DecisionError("arguments must be a JSON object")

    missing = ALLOWED_ACTIONS[action] - arguments.keys()

    if missing:
        raise DecisionError(
            f"missing arguments for {action}: {sorted(missing)}"
        )

    unexpected = arguments.keys() - ALLOWED_ACTIONS[action]

    if unexpected:
        raise DecisionError(
            f"unexpected arguments: {sorted(unexpected)}"
        )

    for key in ALLOWED_ACTIONS[action]:
        value = arguments[key]

        if not isinstance(value, str) or not value.strip():
            raise DecisionError(
                f"argument {key!r} must be a non-empty string"
            )

    summary = decision.get("decision_summary")

    if not isinstance(summary, str) or not summary.strip():
        raise DecisionError(
            "decision_summary must be a non-empty string"
        )
