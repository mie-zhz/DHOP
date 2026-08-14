from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, get_type_hints

@dataclass
class ToolContext:
    working_dir: Path
    agent_state: dict = field(default_factory=dict)

    def resolve(self, path: str) -> Path:
        """Resolve path within the working directory sandbox.

        Auto-strips leading 'runtime/' or 'runtime' prefix since LLM often
        includes it out of habit.
        """
        raw = path.strip()
        # Normalize common LLM prefix habit: runtime/xxx or runtime\xxx
        if raw.startswith("runtime/") or raw.startswith("runtime\\"):
            raw = raw[len("runtime/"):]
        elif raw == "runtime":
            raw = "."
        target = Path(raw)
        if not target.is_absolute():
            target = self.working_dir / target
        resolved = target.resolve()
        sandbox = self.working_dir.resolve()
        if not resolved.is_relative_to(sandbox):
            raise ValueError(f"Path escapes working directory: {path}")
        return resolved


@dataclass
class ToolDef:
    name: str
    handler: Callable
    description: str
    input_schema: dict
    readonly: bool
    parallel: bool


class ToolRegistry:
    def __init__(self, tools: dict[str, ToolDef] | None = None):
        self._tools: dict[str, ToolDef] = dict(tools) if tools else {}

    def register(self, tool_def: ToolDef) -> None:
        self._tools[tool_def.name] = tool_def

    def get(self, name: str) -> ToolDef:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def get_all_schemas(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]

    async def dispatch(self, name: str, input: dict, ctx: ToolContext) -> str:
        tool = self.get(name)
        try:
            result = await tool.handler(**input, ctx=ctx)
            return str(result) if result is not None else ""
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"

    def all_readonly_names(self) -> set[str]:
        return {name for name, t in self._tools.items() if t.readonly}


def _parse_schema_from_signature(func: Callable) -> dict:
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""

    arg_descriptions: dict[str, str] = {}
    args_match = re.search(r"Args:\s*\n((?:[ \t]+.+\n?)*)", doc)
    if args_match:
        current_param: str | None = None
        for line in args_match.group(1).rstrip().split("\n"):
            m = re.match(r"\s+(\w+):\s+(.*)", line)
            if m:
                current_param = m.group(1)
                arg_descriptions[current_param] = m.group(2).strip()
            elif current_param is not None:
                # Continuation line of a multi-line description
                appended = line.strip()
                if appended:
                    arg_descriptions[current_param] += " " + appended

    type_map = {str: "string", int: "integer", float: "number", bool: "boolean"}

    def _resolve_type(hint: Any) -> dict[str, Any]:
        if hint in type_map:
            return {"type": type_map[hint]}
        origin = getattr(hint, "__origin__", None)
        # Handle Optional[X] / X | None
        args = getattr(hint, "__args__", None)
        if args and len(args) == 2 and type(None) in args:
            # Optional: unwrap to the non-None type and recurse
            inner = args[0] if args[1] is type(None) else args[1]
            return _resolve_type(inner)
        if origin is list:
            args = getattr(hint, "__args__", (str,))
            item_hint = args[0] if args else str
            return {"type": "array", "items": {"type": type_map.get(item_hint, "string")}}
        return {"type": "string"}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, param in sig.parameters.items():
        if param_name == "ctx":
            continue
        hint = hints.get(param_name, str)
        prop: dict[str, Any] = _resolve_type(hint)
        if param_name in arg_descriptions:
            prop["description"] = arg_descriptions[param_name]
        properties[param_name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {"type": "object", "properties": properties, "required": required}


_default_registry = ToolRegistry()


def tool(*, name: str, readonly: bool = False, parallel: bool = False):
    def decorator(func: Callable) -> Callable:
        schema = _parse_schema_from_signature(func)
        description = (inspect.getdoc(func) or "").split("\n")[0].strip()
        tool_def = ToolDef(
            name=name,
            handler=func,
            description=description,
            input_schema=schema,
            readonly=readonly,
            parallel=parallel,
        )
        _default_registry.register(tool_def)
        func._tool_def = tool_def
        return func

    return decorator


def create_tool_registry(exclude_names: set[str] | None = None) -> ToolRegistry:
    excluded = exclude_names or set()
    return ToolRegistry({
        t.name: t
        for t in _default_registry._tools.values()
        if t.name not in excluded
    })
