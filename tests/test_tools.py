from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from dhop.optimizer.tools.base import ToolContext, create_tool_registry
from dhop.optimizer.tools.file_tools import read_file, write_file, edit_file, list_directory
from dhop.optimizer.tools.search_tools import grep, glob
from dhop.optimizer.tools.shell_tools import bash, _normalize_runtime_paths
from dhop.optimizer.tools.agent_tools import agent_spawn, agent_list, agent_wait, agent_collect


@pytest.fixture
def tmp_ctx():
    """Create a temporary working directory and ToolContext."""
    with tempfile.TemporaryDirectory() as td:
        yield ToolContext(working_dir=Path(td))


class TestReadFile:
    async def test_reads_small_file(self, tmp_ctx):
        path = tmp_ctx.working_dir / "hello.txt"
        path.write_text("line1\nline2\nline3\n")
        result = await read_file("hello.txt", ctx=tmp_ctx)
        assert "1\tline1" in result
        assert "3\tline3" in result
        assert "... [" not in result

    async def test_offset_and_limit(self, tmp_ctx):
        path = tmp_ctx.working_dir / "nums.txt"
        path.write_text("\n".join(f"line{i}" for i in range(1, 11)) + "\n")
        result = await read_file("nums.txt", offset=3, limit=3, ctx=tmp_ctx)
        assert "3\tline3" in result
        assert "5\tline5" in result
        assert "2 lines above" in result
        assert "5 lines below" in result

    async def test_file_not_found(self, tmp_ctx):
        result = await read_file("nonexistent.txt", ctx=tmp_ctx)
        assert "File not found" in result

    async def test_empty_file(self, tmp_ctx):
        path = tmp_ctx.working_dir / "empty.txt"
        path.write_text("")
        result = await read_file("empty.txt", ctx=tmp_ctx)
        assert result == "(empty file)"

    async def test_runtime_prefix_stripped(self, tmp_ctx):
        path = tmp_ctx.working_dir / "hello.txt"
        path.write_text("world")
        result = await read_file("runtime/hello.txt", ctx=tmp_ctx)
        assert "world" in result

    async def test_runtime_backslash_prefix_stripped(self, tmp_ctx):
        path = tmp_ctx.working_dir / "hello.txt"
        path.write_text("world")
        result = await read_file("runtime\\hello.txt", ctx=tmp_ctx)
        assert "world" in result


class TestWriteFile:
    async def test_write_and_overwrite(self, tmp_ctx):
        await write_file("test.md", "hello", ctx=tmp_ctx)
        assert (tmp_ctx.working_dir / "test.md").read_text() == "hello"
        await write_file("test.md", "world", ctx=tmp_ctx)
        assert (tmp_ctx.working_dir / "test.md").read_text() == "world"

    async def test_creates_parents(self, tmp_ctx):
        await write_file("a/b/c.txt", "nested", ctx=tmp_ctx)
        assert (tmp_ctx.working_dir / "a/b/c.txt").read_text() == "nested"

    async def test_path_escape(self, tmp_ctx):
        result = await write_file("../escape.txt", "bad", ctx=tmp_ctx)
        assert "escapes working directory" in result


class TestEditFile:
    async def test_success(self, tmp_ctx):
        await write_file("edit.txt", "foo bar baz", ctx=tmp_ctx)
        result = await edit_file("edit.txt", old_string="bar", new_string="qux", ctx=tmp_ctx)
        assert "Successfully edited" in result
        assert (tmp_ctx.working_dir / "edit.txt").read_text() == "foo qux baz"

    async def test_not_unique(self, tmp_ctx):
        await write_file("dup.txt", "a a a", ctx=tmp_ctx)
        result = await edit_file("dup.txt", old_string="a", new_string="b", ctx=tmp_ctx)
        assert "found 3 times" in result

    async def test_not_found(self, tmp_ctx):
        await write_file("miss.txt", "hello", ctx=tmp_ctx)
        result = await edit_file("miss.txt", old_string="xyz", new_string="abc", ctx=tmp_ctx)
        assert "not found" in result


class TestListDirectory:
    async def test_lists_files_and_dirs(self, tmp_ctx):
        (tmp_ctx.working_dir / "file.txt").write_text("x")
        (tmp_ctx.working_dir / "subdir").mkdir()
        result = await list_directory(".", ctx=tmp_ctx)
        assert "[FILE] file.txt" in result
        assert "[DIR] subdir" in result

    async def test_empty(self, tmp_ctx):
        result = await list_directory(".", ctx=tmp_ctx)
        assert result == "(empty directory)"


class TestGrep:
    async def test_finds_matches(self, tmp_ctx):
        await write_file("a.txt", "hello world\nfoo bar\nhello again", ctx=tmp_ctx)
        result = await grep("hello", ".", ctx=tmp_ctx)
        assert "a.txt:1: hello world" in result
        assert "a.txt:3: hello again" in result
        assert "foo bar" not in result

    async def test_invalid_regex(self, tmp_ctx):
        result = await grep("[invalid", ".", ctx=tmp_ctx)
        assert "Invalid regex" in result

    async def test_no_matches(self, tmp_ctx):
        await write_file("b.txt", "xyz", ctx=tmp_ctx)
        result = await grep("abc", ".", ctx=tmp_ctx)
        assert result == "No matches found"

    async def test_truncates_at_50(self, tmp_ctx):
        for i in range(60):
            await write_file(f"f{i}.txt", f"match{i}\n", ctx=tmp_ctx)
        result = await grep("match", ".", ctx=tmp_ctx)
        assert "truncated at 50 matches" in result


class TestGlob:
    async def test_finds_pattern(self, tmp_ctx):
        await write_file("x.json", "{}", ctx=tmp_ctx)
        await write_file("y.txt", "hi", ctx=tmp_ctx)
        result = await glob("*.json", ".", ctx=tmp_ctx)
        assert "x.json" in result
        assert "y.txt" not in result

    async def test_no_matches(self, tmp_ctx):
        result = await glob("*.py", ".", ctx=tmp_ctx)
        assert result == "No files matched"


class TestBash:
    async def test_runs_command(self, tmp_ctx):
        result = await bash("echo hello", ctx=tmp_ctx)
        assert "hello" in result

    async def test_respects_working_dir(self, tmp_ctx):
        (tmp_ctx.working_dir / "marker").write_text("")
        result = await bash("ls", ctx=tmp_ctx)
        assert "marker" in result


class TestAgentTools:
    async def test_agent_spawn_without_manager(self, tmp_ctx):
        result = await agent_spawn("test", "directive", ctx=tmp_ctx)
        assert "Agent manager not available" in result

    async def test_agent_list_without_manager(self, tmp_ctx):
        result = await agent_list(ctx=tmp_ctx)
        assert "Agent manager not available" in result

    async def test_agent_wait_without_manager(self, tmp_ctx):
        result = await agent_wait("test", ctx=tmp_ctx)
        assert "Agent manager not available" in result

    async def test_agent_collect_without_manager(self, tmp_ctx):
        result = await agent_collect("test", ctx=tmp_ctx)
        assert "Agent manager not available" in result


class TestSubAgentFork:
    def test_child_context_drops_agent_manager(self):
        """SubAgent fork 时不应继承 _agent_manager，防止级联 spawn。"""
        from dhop.optimizer.subagent import SubAgent
        from dhop.optimizer.optimizer_agent import OptimizerAgent
        from dhop.optimizer.dispatcher import ToolDispatcher
        from dhop.optimizer.compression import ContextCompressor
        from dhop.optimizer.tools import create_tool_registry
        from dhop.optimizer.tools.base import ToolContext
        import copy

        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            registry = create_tool_registry()
            ctx = ToolContext(working_dir=wd)
            ctx.agent_state["_agent_manager"] = "fake_manager_ref"
            dispatcher = ToolDispatcher(registry, ctx)
            compressor = ContextCompressor(token_threshold=100000)

            parent = OptimizerAgent(
                client=None,  # won't call API in this test
                model="test-model",
                tools=registry,
                dispatcher=dispatcher,
                compressor=compressor,
                max_iterations=5,
                working_dir=wd,
                transcript_dir=None,
                system="test system",
                max_tokens=100,
            )

            sub = SubAgent(
                parent=parent,
                name="test_fork",
                directive="test directive",
                agents_dir=wd / "agents",
            )
            child = sub._fork_child()
            assert "_agent_manager" not in child.dispatcher.ctx.agent_state
            # 但 owned_paths 等其他 state 应该正常保留（当前没有其他 state）


class TestRegistry:
    def test_all_tools_registered(self):
        registry = create_tool_registry()
        names = {t.name for t in registry._tools.values()}
        expected = {
            "read_file", "write_file", "append_file", "edit_file", "list_directory",
            "grep", "glob", "bash",
            "agent_spawn", "spawn_agent", "agent_list", "agent_wait", "agent_collect",
        }
        assert names == expected

    def test_tool_schemas(self):
        registry = create_tool_registry()
        rf = registry.get("read_file")
        assert rf.input_schema["properties"]["path"]["type"] == "string"
        assert "offset" in rf.input_schema["properties"]
        assert "limit" in rf.input_schema["properties"]
        assert rf.readonly is True
        assert rf.parallel is True

        spawn = registry.get("agent_spawn")
        assert "directive" in spawn.input_schema["properties"]
        assert spawn.input_schema["properties"]["owned_paths"]["type"] == "array"
        assert spawn.readonly is False
        assert spawn.parallel is False


class TestNormalizeRuntimePaths:
    def test_cd_runtime_prefix(self):
        assert _normalize_runtime_paths("cd runtime/iter_001") == "cd ./iter_001"

    def test_cat_runtime_prefix(self):
        assert _normalize_runtime_paths("cat runtime/history.jsonl") == "cat ./history.jsonl"

    def test_python_runtime_prefix(self):
        assert _normalize_runtime_paths("python runtime/script.py") == "python ./script.py"

    def test_pipeline_runtime_prefix(self):
        assert (
            _normalize_runtime_paths("cat runtime/a.json | python3 runtime/b.py")
            == "cat ./a.json | python3 ./b.py"
        )

    def test_no_false_positive_in_string_literal(self):
        # 字符串中的 runtime/ 不应被替换
        assert (
            _normalize_runtime_paths('echo "runtime/config.yaml"')
            == 'echo "runtime/config.yaml"'
        )

    def test_no_false_positive_in_grep_pattern(self):
        # grep 模式参数中的 runtime/ 不应被替换
        assert (
            _normalize_runtime_paths("grep 'runtime/' log.txt")
            == "grep 'runtime/' log.txt"
        )

    def test_cd_runtime_without_slash(self):
        # cd runtime && ... 应变为 cd . && ...
        assert _normalize_runtime_paths("cd runtime && python3 script.py") == "cd . && python3 script.py"

    def test_cd_runtime_semicolon(self):
        assert _normalize_runtime_paths("cd runtime; ls") == "cd .; ls"

    def test_cd_runtime_pipe(self):
        assert _normalize_runtime_paths("cd runtime | cat") == "cd . | cat"

    def test_cd_runtime_end(self):
        assert _normalize_runtime_paths("cd runtime") == "cd ."

    def test_no_false_positive_grep_runtime_word(self):
        # grep 后面跟 runtime 作为搜索词不应被替换
        assert _normalize_runtime_paths("grep runtime log.txt") == "grep runtime log.txt"
