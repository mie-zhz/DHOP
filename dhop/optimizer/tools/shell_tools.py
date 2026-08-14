from __future__ import annotations

import asyncio
import re

from .base import ToolContext, tool


def _normalize_runtime_paths(command: str) -> str:
    """把命令中的 runtime/ 路径前缀替换为 ./，兼容 LLM 习惯.

    bash 的 cwd 已设为 working_dir（即 runtime 目录），因此所有 runtime/ 前缀
    均应替换为 ./，但不替换引号里的搜索词或字符串字面量。
    """
    def normalize_unquoted(segment: str) -> str:
        segment = re.sub(r'\bruntime/', './', segment)
        return re.sub(r'\bcd runtime(?=\s|[&|;)]|$)', 'cd .', segment)

    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                parts.append("".join(buf))
                buf = []
                quote = None
        elif ch in {"'", '"'}:
            if buf:
                parts.append(normalize_unquoted("".join(buf)))
                buf = []
            quote = ch
            buf.append(ch)
        else:
            buf.append(ch)
        i += 1

    if buf:
        text = "".join(buf)
        parts.append(text if quote else normalize_unquoted(text))
    return "".join(parts)


@tool(name="bash", readonly=False, parallel=False)
async def bash(command: str, ctx: ToolContext) -> str:
    """Execute a shell command.

    Args:
        command: Shell command to run.
    """
    command = _normalize_runtime_paths(command)
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(ctx.working_dir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return "Error: Command timed out after 120s."
    output = stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace")
        if output:
            output += f"\n[exit code {proc.returncode}] {err}"
        else:
            output = f"[exit code {proc.returncode}] {err}"
    if len(output) > 50000:
        output = output[:50000] + f"\n... [truncated, total {len(output)} chars]"
    return output
