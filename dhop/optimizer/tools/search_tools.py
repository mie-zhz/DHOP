from __future__ import annotations

import re as _re

from .base import ToolContext, tool

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache"}


@tool(name="grep", readonly=True, parallel=True)
async def grep(pattern: str, path: str, ctx: ToolContext) -> str:
    """Search for a regex pattern in files under a directory.

    Args:
        pattern: Regex pattern to search for.
        path: File or directory path to search in.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    try:
        regex = _re.compile(pattern)
    except _re.error as e:
        return f"Error: Invalid regex: {e}"
    matches: list[str] = []
    files_to_search = [target] if target.is_file() else sorted(
        f for f in target.rglob("*") if not any(p.name in _SKIP_DIRS for p in f.relative_to(target).parents)
    )
    for f in files_to_search:
        if not f.is_file():
            continue
        try:
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    rel = f.relative_to(ctx.working_dir) if f.is_relative_to(ctx.working_dir) else f
                    matches.append(f"{rel}:{i}: {line.strip()}")
                    if len(matches) >= 50:
                        return "\n".join(matches) + "\n... [truncated at 50 matches]"
        except Exception:
            continue
    return "\n".join(matches) if matches else "No matches found"


@tool(name="glob", readonly=True, parallel=True)
async def glob(pattern: str, path: str, ctx: ToolContext) -> str:
    """Find files matching a glob pattern.

    Args:
        pattern: Glob pattern (e.g., '**/*.json').
        path: Base directory to search from.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    try:
        matches = sorted(target.glob(pattern))
    except Exception as e:
        return f"Error: {e}"
    if not matches:
        return "No files matched"
    lines = []
    for m in matches[:100]:
        rel = m.relative_to(ctx.working_dir) if m.is_relative_to(ctx.working_dir) else m
        lines.append(str(rel))
    if len(matches) > 100:
        lines.append(f"... [{len(matches) - 100} more matches]")
    return "\n".join(lines)
