from __future__ import annotations

import os

from .base import ToolContext, tool


def _get_read_file_limit_cap() -> int:
    """Read hard cap from env var. Default 50."""
    val = os.environ.get("DHOP_READ_FILE_LIMIT", "50")
    try:
        n = int(val)
        return max(1, n)
    except (ValueError, TypeError):
        return 50


@tool(name="read_file", readonly=True, parallel=True)
async def read_file(
    path: str, offset: int = 1, limit: int | None = None, ctx: ToolContext = None
) -> str:
    """Read up to N lines from a file (use offset to page).

    Use grep first to locate specific samples or patterns, then read_file
    with offset to inspect them. Do NOT page through entire files
    sequentially — that wastes tool iterations.

    Args:
        path: Absolute or relative file path.
        offset: Line number to start reading from (1-indexed, default 1).
        limit: Max lines to return. Defaults to DHOP_READ_FILE_LIMIT env
            var (50). Hard-capped at the same value.
    """
    cap = _get_read_file_limit_cap()
    requested = cap if limit is None else limit
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    if not target.exists():
        return f"Error: File not found: {path}"
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            content = target.read_text(encoding="latin-1")
        except Exception as e:
            return f"Error: Cannot read file: {e}"

    lines = content.splitlines(keepends=True)
    total_lines = len(lines)

    max_lines = min(max(1, requested), cap)
    start = max(0, offset - 1)
    end = min(total_lines, start + max_lines)

    if total_lines == 0:
        return "(empty file)"

    selected = lines[start:end]
    # cat -n format
    numbered = []
    for i, line in enumerate(selected):
        clean = line.rstrip("\n\r")
        numbered.append(f"{i + start + 1:>6}\t{clean}")

    result = "\n".join(numbered)
    parts: list[str] = []
    if start > 0:
        parts.append(f"... [{start} lines above]\n")
    parts.append(result)
    if end < total_lines:
        parts.append(f"\n... [{total_lines - end} lines below, {total_lines} total]")
    return "".join(parts)


@tool(name="write_file", readonly=False, parallel=False)
async def write_file(path: str, content: str, ctx: ToolContext) -> str:
    """Write content to a file, creating parent directories as needed.

    Args:
        path: File path to write.
        content: Content to write.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    lines = content.count("\n") + (0 if content.endswith("\n") else 1)
    return f"Successfully wrote {len(content)} chars ({lines} lines) to {path}"


@tool(name="append_file", readonly=False, parallel=False)
async def append_file(path: str, content: str, ctx: ToolContext) -> str:
    """Append content to a file, creating parent directories as needed.

    Args:
        path: File path to append.
        content: Content to append.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        f.write(content)
    total_size = target.stat().st_size
    total_lines = sum(1 for _ in open(target, encoding="utf-8"))
    return f"Successfully appended {len(content)} chars to {path} (file now {total_lines} lines, {total_size} bytes)"


@tool(name="edit_file", readonly=False, parallel=False)
async def edit_file(path: str, old_string: str, new_string: str, ctx: ToolContext) -> str:
    """Replace an exact string match in a file.

    Args:
        path: File path to edit.
        old_string: Text to find (must be unique in file).
        new_string: Replacement text.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    if not target.exists():
        return f"Error: File not found: {path}"
    content = target.read_text(encoding="utf-8")
    count = content.count(old_string)
    if count == 0:
        return f"Error: old_string not found in {path}"
    if count > 1:
        return f"Error: old_string found {count} times in {path}, must be unique"
    new_content = content.replace(old_string, new_string, 1)
    target.write_text(new_content, encoding="utf-8")
    return f"Successfully edited {path}"


@tool(name="list_directory", readonly=True, parallel=True)
async def list_directory(path: str, ctx: ToolContext) -> str:
    """List files and directories in a directory.

    Args:
        path: Directory path to list.
    """
    try:
        target = ctx.resolve(path)
    except ValueError as e:
        return f"Error: {e}"
    if not target.is_dir():
        return f"Error: Not a directory: {path}"
    entries = []
    for item in sorted(target.iterdir(), key=lambda x: x.name):
        marker = "[DIR]" if item.is_dir() else "[FILE]"
        size = ""
        if item.is_file():
            try:
                size = f" ({item.stat().st_size} bytes)"
            except OSError:
                pass
        entries.append(f"{marker} {item.name}{size}")
    return "\n".join(entries) if entries else "(empty directory)"
