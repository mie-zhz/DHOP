"""Unit tests for the custom agent harness framework."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dhop.optimizer.protocol import AgentResult, RunnerResult
from dhop.optimizer.tools.base import ToolContext, ToolRegistry, ToolDef, create_tool_registry
from dhop.optimizer.dispatcher import ToolDispatcher
from dhop.optimizer.compression import ContextCompressor
from dhop.optimizer.optimizer_agent import OptimizerAgent
from dhop.optimizer.agent_adapter import OptimizerAgentAdapter


# -- Protocol tests --

class TestProtocol:
    def test_agent_result_defaults(self):
        r = AgentResult(final_text="hello")
        assert r.status_code == "ok"
        assert r.status_message is None
        assert r.tool_calls_made == 0

    def test_runner_result_fields(self):
        r = RunnerResult(
            final_text="ok",
            proposals_found=["a", "b"],
            transcript_paths=[Path("/tmp/x.json")],
            continuation_count=3,
            status_code="api_error",
            status_message="timeout",
        )
        assert r.proposals_found == ["a", "b"]
        assert r.continuation_count == 3
        assert r.status_code == "api_error"
        assert r.status_message == "timeout"


# -- Tool registry tests --

class TestToolRegistry:
    def test_create_registry_has_all_tools(self):
        reg = create_tool_registry()
        names = {t.name for t in reg._tools.values()}
        assert "read_file" in names
        assert "write_file" in names
        assert "edit_file" in names
        assert "list_directory" in names
        assert "grep" in names
        assert "glob" in names
        assert "bash" in names

    def test_get_all_schemas_format(self):
        reg = create_tool_registry()
        schemas = reg.get_all_schemas()
        assert len(schemas) == 13
        for s in schemas:
            assert "name" in s
            assert "description" in s
            assert "input_schema" in s
            assert s["input_schema"]["type"] == "object"

    def test_readonly_names(self):
        reg = create_tool_registry()
        readonly = reg.all_readonly_names()
        assert "read_file" in readonly
        assert "grep" in readonly
        assert "glob" in readonly
        assert "list_directory" in readonly
        assert "write_file" not in readonly
        assert "bash" not in readonly

    def test_unknown_tool_raises(self):
        reg = create_tool_registry()
        with pytest.raises(KeyError, match="Unknown tool"):
            reg.get("nonexistent")

    def test_agent_spawn_alias_is_registered(self):
        reg = create_tool_registry()
        assert reg.get("agent_spawn").handler is reg.get("spawn_agent").handler

    @pytest.mark.asyncio
    async def test_dispatch_read_file(self, tmp_path):
        reg = create_tool_registry()
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world", encoding="utf-8")
        ctx = ToolContext(working_dir=tmp_path)
        result = await reg.dispatch("read_file", {"path": "test.txt"}, ctx)
        assert "hello world" in result
        assert "1\thello world" in result

    @pytest.mark.asyncio
    async def test_dispatch_write_file(self, tmp_path):
        reg = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        result = await reg.dispatch("write_file", {"path": "out.txt", "content": "data"}, ctx)
        assert "Successfully" in result
        assert (tmp_path / "out.txt").read_text() == "data"

    @pytest.mark.asyncio
    async def test_dispatch_list_directory(self, tmp_path):
        reg = create_tool_registry()
        (tmp_path / "file1.txt").write_text("a")
        (tmp_path / "subdir").mkdir()
        ctx = ToolContext(working_dir=tmp_path)
        result = await reg.dispatch("list_directory", {"path": "."}, ctx)
        assert "[FILE] file1.txt" in result
        assert "[DIR] subdir" in result


# -- Dispatcher tests --

class TestToolDispatcher:
    @pytest.mark.asyncio
    async def test_dispatch_all_returns_tool_results(self, tmp_path):
        reg = create_tool_registry()
        (tmp_path / "a.txt").write_text("content A")
        (tmp_path / "b.txt").write_text("content B")
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(reg, ctx)

        blocks = [
            {"id": "call_1", "name": "read_file", "input": {"path": "a.txt"}},
            {"id": "call_2", "name": "read_file", "input": {"path": "b.txt"}},
        ]
        results = await dispatcher.dispatch_all(blocks)
        assert len(results) == 2
        assert results[0]["type"] == "tool_result"
        assert results[0]["tool_use_id"] == "call_1"
        assert "content A" in results[0]["content"]
        assert "content B" in results[1]["content"]

    @pytest.mark.asyncio
    async def test_dispatch_write_is_sequential_after_read(self, tmp_path):
        reg = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(reg, ctx)

        blocks = [
            {"id": "call_1", "name": "read_file", "input": {"path": "nonexistent"}},
            {"id": "call_2", "name": "read_file", "input": {"path": "also_nonexistent"}},
            {"id": "call_3", "name": "write_file", "input": {"path": "out.txt", "content": "x"}},
        ]
        results = await dispatcher.dispatch_all(blocks)
        assert len(results) == 3
        assert results[2]["tool_use_id"] == "call_3"

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_result(self, tmp_path):
        reg = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(reg, ctx)

        results = await dispatcher.dispatch_all([
            {"id": "call_unknown", "name": "missing_tool", "input": {"task": "x"}},
        ])

        assert len(results) == 1
        assert results[0]["type"] == "tool_result"
        assert results[0]["tool_use_id"] == "call_unknown"
        assert results[0]["is_error"] is True
        assert "Unknown tool `missing_tool`" in results[0]["content"]
        assert "Available tools:" in results[0]["content"]

    @staticmethod
    def _partition_waves(blocks, readonly_names):
        return ToolDispatcher._partition_waves(blocks, readonly_names)

    def test_partition_all_read(self):
        blocks = [
            {"id": "1", "name": "read_file"},
            {"id": "2", "name": "grep"},
            {"id": "3", "name": "glob"},
        ]
        waves = self._partition_waves(blocks, {"read_file", "grep", "glob"})
        assert len(waves) == 1
        assert len(waves[0]) == 3

    def test_partition_read_then_write(self):
        blocks = [
            {"id": "1", "name": "read_file"},
            {"id": "2", "name": "read_file"},
            {"id": "3", "name": "write_file"},
        ]
        waves = self._partition_waves(blocks, {"read_file"})
        assert len(waves) == 2
        assert len(waves[0]) == 2  # read wave
        assert len(waves[1]) == 1  # write wave

    @pytest.mark.asyncio
    async def test_truncates_large_tool_result_to_spill_file(self, tmp_path):
        async def big_output(ctx: ToolContext) -> str:
            return "x" * 1000

        reg = ToolRegistry()
        reg.register(ToolDef(
            name="big_output",
            handler=big_output,
            description="Return a large output",
            input_schema={"type": "object", "properties": {}, "required": []},
            readonly=True,
            parallel=True,
        ))
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(reg, ctx, max_result_tokens=20, max_wave_tokens=20)

        results = await dispatcher.dispatch_all([
            {"id": "call/1", "name": "big_output", "input": {}},
        ])

        content = results[0]["content"]
        assert "[tool output truncated]" in content
        assert "full_output_path: temp/tool_results/call_1.txt" in content
        assert (tmp_path / "temp" / "tool_results" / "call_1.txt").read_text() == "x" * 1000


# -- Compressor tests --

class TestContextCompressor:
    def test_estimate_tokens_returns_positive(self):
        comp = ContextCompressor()
        msgs = [{"role": "user", "content": "Hello world"}]
        tokens = comp.estimate_tokens(msgs)
        assert tokens > 0

    def test_estimate_tokens_cjk(self):
        comp = ContextCompressor()
        msgs = [{"role": "user", "content": "这是一段中文文本"}]
        tokens = comp.estimate_tokens(msgs)
        assert tokens > 0

    def test_estimate_tokens_counts_thinking_blocks(self):
        comp = ContextCompressor()
        without_thinking = [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}]
        with_thinking = [{
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hidden reasoning " * 100},
                {"type": "text", "text": "ok"},
            ],
        }]

        assert comp.estimate_tokens(with_thinking) > comp.estimate_tokens(without_thinking)

    @pytest.mark.asyncio
    async def test_maybe_compress_below_threshold(self):
        comp = ContextCompressor(token_threshold=999999)
        msgs = [{"role": "user", "content": "short"}]
        client = MagicMock()
        result = await comp.maybe_compress(msgs, client, "model")
        assert result is False
        assert len(msgs) == 1

    def test_projected_tokens_uses_api_usage_anchor(self):
        comp = ContextCompressor(context_window=262144, max_tokens=16384)
        msgs = [{"role": "user", "content": "prompt"}]
        comp.note_api_response(msgs, MagicMock(input_tokens=245761, output_tokens=0))

        assert comp.projected_tokens(msgs) >= comp.hard_input_limit

    @pytest.mark.asyncio
    async def test_compression_anchor_does_not_duplicate_system(self):
        comp = ContextCompressor(token_threshold=1, system="SYSTEM")
        comp.set_static_request_context(system="SYSTEM", tools=[])
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "new"},
        ]
        response = MagicMock()
        response.content = [MagicMock(text="summary")]
        client = MagicMock()
        client.messages.create = AsyncMock(return_value=response)

        assert await comp.force_compress(msgs, client, "model") is True
        assert "SYSTEM" not in msgs[0]["content"]
        assert msgs[0]["content"].startswith("<current_task>")


# -- OptimizerAgent tests --

class TestOptimizerAgent:
    def _make_agent(self, tmp_path, **overrides):
        registry = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(registry, ctx)
        compressor = ContextCompressor(token_threshold=999999)
        client = MagicMock(spec=["messages"])
        client.messages = MagicMock()
        defaults = dict(
            client=client,
            model="test-model",
            tools=registry,
            dispatcher=dispatcher,
            compressor=compressor,
            working_dir=tmp_path,
            transcript_dir=tmp_path / "transcripts",
            max_iterations=10,
            api_retry_limit=0,
        )
        defaults.update(overrides)
        return OptimizerAgent(**defaults)

    @pytest.mark.asyncio
    async def test_agent_loop_end_turn(self, tmp_path):
        agent = self._make_agent(tmp_path)
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=50)
        mock_response.content = [MagicMock(type="text", text="Final answer")]
        agent.client.messages.create = AsyncMock(return_value=mock_response)

        result = await agent.run("test prompt")
        assert result.final_text == "Final answer"
        assert result.status_code == "ok"
        assert result.iterations_used == 1
        assert agent.compressor.last_api_context_tokens == 150
        assert agent.compressor.last_api_message_count == len(agent.messages)

    def test_agent_loop_passes_native_thinking_when_enabled(self, tmp_path):
        agent = self._make_agent(tmp_path, enable_thinking=True, thinking_budget=1234)
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=50)
        mock_response.content = [MagicMock(type="text", text="Final answer")]
        agent.client.messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(agent.run("test prompt"))

        kwargs = agent.client.messages.create.await_args.kwargs
        assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1234}

    def test_agent_loop_omits_native_thinking_when_disabled(self, tmp_path):
        agent = self._make_agent(tmp_path)
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=50)
        mock_response.content = [MagicMock(type="text", text="Final answer")]
        agent.client.messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(agent.run("test prompt"))

        kwargs = agent.client.messages.create.await_args.kwargs
        assert kwargs["thinking"] is anthropic.NOT_GIVEN

    @pytest.mark.asyncio
    async def test_agent_loop_tool_use_then_end(self, tmp_path):
        agent = self._make_agent(tmp_path)
        (tmp_path / "test.txt").write_text("file content")

        # First response: tool_use
        tool_response = MagicMock()
        tool_response.stop_reason = "tool_use"
        tool_response.usage = MagicMock(input_tokens=200, output_tokens=100)
        tool_block = MagicMock(type="tool_use", id="call_1", input={"path": "test.txt"})
        tool_block.name = "read_file"
        tool_response.content = [tool_block]

        # Second response: end_turn
        end_response = MagicMock()
        end_response.stop_reason = "end_turn"
        end_response.usage = MagicMock(input_tokens=300, output_tokens=50)
        end_response.content = [MagicMock(type="text", text="Done reading")]
        agent.client.messages.create = AsyncMock(side_effect=[tool_response, end_response])

        result = await agent.run("read test.txt")
        assert result.final_text == "Done reading"
        assert result.tool_calls_made == 1
        assert result.iterations_used == 2

    @pytest.mark.asyncio
    async def test_agent_loop_api_error(self, tmp_path):
        import anthropic
        agent = self._make_agent(tmp_path)
        agent.client.messages.create = AsyncMock(
            side_effect=anthropic.APIError(message="rate limit", request=MagicMock(), body=None)
        )

        result = await agent.run("test prompt")
        assert result.status_code == "api_error"
        assert result.status_message is not None
        assert "API error" in result.status_message
        assert agent.client.messages.create.await_count == 1

    @pytest.mark.asyncio
    async def test_agent_loop_api_retry_recovers(self, tmp_path):
        import anthropic
        agent = self._make_agent(tmp_path, api_retry_limit=1)
        ok = MagicMock()
        ok.stop_reason = "end_turn"
        ok.usage = MagicMock(input_tokens=10, output_tokens=5)
        ok.content = [MagicMock(type="text", text="recovered")]
        agent.client.messages.create = AsyncMock(
            side_effect=[
                anthropic.APIError(message="temporary 502", request=MagicMock(), body=None),
                ok,
            ]
        )

        result = await agent.run("test prompt")
        assert result.status_code == "ok"
        assert result.final_text == "recovered"
        assert agent.client.messages.create.await_count == 2

    @pytest.mark.asyncio
    async def test_agent_loop_retries_gateway_error(self, tmp_path):
        class DummyCompressor(ContextCompressor):
            def estimate_tokens(self, messages):
                return 1000

            async def maybe_compress(self, messages, client, model):
                return False

            async def force_compress(self, messages, client, model):
                messages[:] = [
                    {"role": "user", "content": "anchor"},
                    {"role": "user", "content": "<context_summary>summary</context_summary>"},
                    {"role": "assistant", "content": "Understood."},
                    messages[-1],
                ]
                return True

        compressor = DummyCompressor(token_threshold=100)
        agent = self._make_agent(tmp_path, compressor=compressor, api_retry_limit=1)
        agent.messages = [
            {"role": "user", "content": "anchor"},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "old tool result"},
        ]

        response = httpx.Response(
            502,
            request=httpx.Request("POST", "http://gateway/v1/messages"),
            json={"detail": "All backends failed. Last: Server error '500 Internal Server Error' for url 'http://backend/v1/messages'"},
        )
        overflow = anthropic.APIStatusError(
            "All backends failed. Last: Server error '500 Internal Server Error' for url 'http://backend/v1/messages'",
            response=response,
            body=None,
        )
        ok = MagicMock()
        ok.stop_reason = "end_turn"
        ok.usage = MagicMock(input_tokens=10, output_tokens=5)
        ok.content = [MagicMock(type="text", text="recovered")]
        agent.client.messages.create = AsyncMock(side_effect=[overflow, ok])

        result = await agent.run("next prompt")

        assert result.status_code == "ok"
        assert result.final_text == "recovered"
        assert agent.client.messages.create.await_count == 2

    @pytest.mark.asyncio
    async def test_agent_loop_context_overflow_status(self, tmp_path):
        class OverflowCompressor(ContextCompressor):
            @property
            def hard_input_limit(self):
                return 10

            def projected_tokens(self, messages):
                return 100

            async def maybe_compress(self, messages, client, model):
                return False

            async def force_compress(self, messages, client, model):
                return False

        agent = self._make_agent(tmp_path, compressor=OverflowCompressor(token_threshold=1))
        agent.client.messages.create = AsyncMock()

        result = await agent.run("test prompt")

        assert result.status_code == "context_overflow"
        assert result.status_message is not None
        assert agent.client.messages.create.await_count == 0

    @pytest.mark.asyncio
    async def test_transcript_logging(self, tmp_path):
        agent = self._make_agent(tmp_path)
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_response.content = [MagicMock(type="text", text="ok")]
        agent.client.messages.create = AsyncMock(return_value=mock_response)

        await agent.run("test")
        transcript_dir = tmp_path / "transcripts"
        assert transcript_dir.exists()
        files = list(transcript_dir.glob("call_*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert data["stop_reason"] == "end_turn"


# -- Adapter tests --

class TestOptimizerAgentAdapter:
    @pytest.mark.asyncio
    async def test_run_returns_runner_result(self, tmp_path):
        registry = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(registry, ctx)
        compressor = ContextCompressor(token_threshold=999999)
        client = MagicMock()
        client.messages = MagicMock()

        agent_loop = OptimizerAgent(
            client=client, model="m", tools=registry, dispatcher=dispatcher,
            compressor=compressor, working_dir=tmp_path,
        )
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_response.content = [MagicMock(type="text", text="result")]
        client.messages.create = AsyncMock(return_value=mock_response)

        proposals_dir = tmp_path / "proposals"
        proposals_dir.mkdir()
        adapter = OptimizerAgentAdapter(agent_loop, proposals_dir)
        session_dir = tmp_path / "session"

        rr = await adapter.run("prompt", session_dir=session_dir)
        assert isinstance(rr, RunnerResult)
        assert rr.final_text == "result"
        assert rr.continuation_count == 0

    @pytest.mark.asyncio
    async def test_continue_run_increments_count(self, tmp_path):
        registry = create_tool_registry()
        ctx = ToolContext(working_dir=tmp_path)
        dispatcher = ToolDispatcher(registry, ctx)
        compressor = ContextCompressor(token_threshold=999999)
        client = MagicMock()
        client.messages = MagicMock()

        agent_loop = OptimizerAgent(
            client=client, model="m", tools=registry, dispatcher=dispatcher,
            compressor=compressor, working_dir=tmp_path,
        )
        mock_response = MagicMock()
        mock_response.stop_reason = "end_turn"
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_response.content = [MagicMock(type="text", text="ok")]
        client.messages.create = AsyncMock(return_value=mock_response)

        proposals_dir = tmp_path / "proposals"
        proposals_dir.mkdir()
        adapter = OptimizerAgentAdapter(agent_loop, proposals_dir)
        session_dir = tmp_path / "session"
        prior = RunnerResult(final_text="")

        rr = await adapter.continue_run("cont", session_dir=session_dir, prior_result=prior)
        assert rr.continuation_count == 1


# -- Run async tests with pytest-asyncio --

@pytest.fixture(autouse=True)
def _setup_async():
    pass
