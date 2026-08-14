from __future__ import annotations

from .base import ToolContext, tool


@tool(name="spawn_agent", readonly=False, parallel=False)
@tool(name="agent_spawn", readonly=False, parallel=False)
async def agent_spawn(
    name: str,
    directive: str,
    owned_paths: list[str] | None = None,
    ctx: ToolContext = None,
) -> str:
    """Spawn a background exploration subagent.

    Launches a forked worker that inherits the parent's system prompt, tools, and
    conversation context, then appends a boilerplate directive. The worker runs
    independently in the background and persists its result to disk.

    IMPORTANT: After spawning, you can call `agent_wait` to wait for the subagent
    to finish before you can read its result. Do NOT attempt to read the result
    file directly before waiting.

    Typical workflow:
      1. agent_spawn(name="...", directive="...")
      2. agent_wait(name="...")  ← required
      3. agent_collect(name="...") or read_file

    Args:
        name: Unique identifier for the subagent (snake_case recommended).
        directive: A complete, self-contained task description. Write it like a briefing
            for a smart colleague who just walked in — include what to do, why it matters,
            what you've already ruled out, and relevant file paths. Avoid vague instructions
            like "explore and report"; be specific about scope and deliverables.
        owned_paths: Optional list of paths the subagent is allowed to write. Used to
            sandbox the worker's file-system mutations.
    """
    manager = ctx.agent_state.get("_agent_manager") if ctx else None
    if manager is None:
        return "Error: Agent manager not available. Subagent spawning is disabled in this session."
    try:
        manager.spawn(name, directive, owned_paths)
        return (
            f"Agent '{name}' spawned successfully.\n"
            f"IMPORTANT: The agent is running in the background. "
            f"You can call `agent_wait(name='{name}')` before reading its result.\n"
            f"After waiting, use `agent_collect(name='{name}')` to retrieve the output."
        )
    except Exception as e:
        return f"Error: {e}"


@tool(name="agent_list", readonly=True, parallel=True)
async def agent_list(ctx: ToolContext) -> str:
    """List all subagents and their current status.

    Returns a markdown table with name, status, and has_result columns.
    Safe to call at any time — it never blocks.

    Args:
        ctx: Tool context.
    """
    manager = ctx.agent_state.get("_agent_manager") if ctx else None
    if manager is None:
        return "Error: Agent manager not available."
    agents = manager.list_agents()
    if not agents:
        return "No subagents currently registered."
    lines = ["| name | status | has_result |", "|---|---|---|"]
    for a in agents:
        lines.append(f"| {a['name']} | {a['status']} | {a['has_result']} |")
    return "\n".join(lines)


@tool(name="agent_wait", readonly=True, parallel=False)
async def agent_wait(name: str, timeout: int = 300, ctx: ToolContext = None) -> str:
    """Wait for a subagent to complete.

    Blocks until the named subagent finishes or the timeout elapses.
    Use this when you need a subagent's result before you can proceed.
    If you have other independent work to do, skip waiting and call
    agent_list / agent_collect later.

    Args:
        name: Name of the subagent to wait for.
        timeout: Maximum seconds to wait (default 300).
    """
    manager = ctx.agent_state.get("_agent_manager") if ctx else None
    if manager is None:
        return "Error: Agent manager not available."
    try:
        status = await manager.wait(name, timeout=timeout)
        return f"Agent '{name}' finished with status: {status}"
    except Exception as e:
        return f"Error waiting for agent '{name}': {e}"


@tool(name="agent_collect", readonly=True, parallel=True)
async def agent_collect(name: str, ctx: ToolContext) -> str:
    """Collect the result from a completed subagent.

    Returns the structured report written by the subagent (the "Output"
    section of its result file). If the subagent is still running, returns
    a status message instead.

    Args:
        name: Name of the subagent.
    """
    manager = ctx.agent_state.get("_agent_manager") if ctx else None
    if manager is None:
        return "Error: Agent manager not available."
    try:
        return manager.collect(name)
    except Exception as e:
        return f"Error collecting result from agent '{name}': {e}"
