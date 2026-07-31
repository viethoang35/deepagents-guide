"""Human-in-the-loop helpers: approve/reject decisions and resume interrupted runs."""


from langgraph.types import Command


def resolve_decisions(action_requests: list[dict], interactive: bool) -> list[dict]:
    """Build approve/reject decisions for each pending tool call."""
    decisions = []
    for req in action_requests:
        name = req["name"]
        args = req.get("args", {})
        if not interactive:
            print(f"  [auto-approve demo] {name}({args})")
            decisions.append({"type": "approve"})
            continue
        print(f"\n  Tool needs approval: {name}({args})")
        choice = input("  approve / reject? [a/r]: ").strip().lower()
        decisions.append({"type": "approve" if choice == "a" else "reject"})
    return decisions


def resume_interrupts(agent, config: dict, *, interactive: bool) -> None:
    """Resume an agent through every pending HITL interrupt until the graph settles."""
    state = agent.get_state(config)
    while state.interrupts:
        interrupt_value = state.interrupts[0].value
        decisions = resolve_decisions(interrupt_value["action_requests"], interactive)
        agent.invoke(Command(resume={"decisions": decisions}), config=config)
        state = agent.get_state(config)


def run_to_completion(
    agent,
    config: dict,
    user_msg: str,
    *,
    interactive: bool = False,
) -> str:
    """Invoke the agent and auto-resume through HITL until done. Returns final content."""
    agent.invoke({"messages": [{"role": "user", "content": user_msg}]}, config=config)
    resume_interrupts(agent, config, interactive=interactive)

    state = agent.get_state(config)
    messages = state.values.get("messages", [])
    final = messages[-1] if messages else None
    return getattr(final, "content", str(final))
