from agent.loop import run_agent


def lookup_decision(name="scratch"):
    return {
        "action": "lookup_defect",
        "arguments": {"name": name},
        "decision_summary": "Verified data required.",
    }


def finish_decision():
    return {
        "action": "finish",
        "arguments": {
            "answer": "Подряпина — пошкодження поверхні."
        },
        "decision_summary": "Goal reached.",
    }


def test_finish():
    decisions = iter([
        lookup_decision(),
        finish_decision(),
    ])

    def decide(goal, observations, step, max_steps):
        return next(decisions)

    state = run_agent("Що таке подряпина?", decide=decide)

    assert state.finished
    assert state.stop_reason == "finish"
    assert state.step == 2
    assert state.llm_calls == 2
    assert len(state.observations) == 1
    assert state.final_answer is not None


def test_max_steps():
    def decide(goal, observations, step, max_steps):
        return lookup_decision()

    state = run_agent(
        "Недосяжна мета",
        decide=decide,
        max_steps=4,
        max_llm_calls=6,
    )

    assert state.finished
    assert state.stop_reason == "max_steps"
    assert state.step == 4
    assert state.llm_calls == 4


def test_unknown_action_recovery():
    decisions = iter([
        {
            "action": "unknown_action",
            "arguments": {},
            "decision_summary": "Invalid action.",
        },
        lookup_decision(),
        finish_decision(),
    ])

    def decide(goal, observations, step, max_steps):
        if step == 2:
            assert observations[-1].startswith("ERROR:")
        return next(decisions)

    state = run_agent("Тест відновлення", decide=decide)

    assert state.stop_reason == "finish"
    assert state.step == 3
    assert state.trace[0]["action"] == "rejected"
    assert state.observations[0].startswith("ERROR:")


def test_max_llm_calls():
    def decide(goal, observations, step, max_steps):
        return lookup_decision()

    state = run_agent(
        "Перевірка бюджету LLM",
        decide=decide,
        max_steps=6,
        max_llm_calls=2,
    )

    assert state.finished
    assert state.stop_reason == "max_llm_calls"
    assert state.llm_calls == 2
    assert state.step == 2
