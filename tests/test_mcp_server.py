"""Tests for the MCP server, driven through the SDK's in-memory ``Client``.

Covers:
- Tool listing — names, titles, read-only annotations, input schema bounds
- deepseek_search — formatted results, count / ori_question passthrough, out-of-range count, long-query notice,
  empty results, missing key, API / validation / unexpected errors, overall deadline
- deepseek_fetch — cleaned Markdown, truncation, empty page, invalid URL, 404, deadline, unexpected errors
- format_search / format_page — exact text
- main() — --version, missing ``mcp`` extra, other import errors, stdio run
"""

from __future__ import annotations

import asyncio
import logging
import sys

import httpx
import pytest
from mcp import Client
from mcp.server import MCPServer

from hermes_deepseek_search import __version__, mcp_server
from hermes_deepseek_search.core import DeepSeekClient, FetchResult, SearchResponse, SearchResult
from hermes_deepseek_search.mcp_server import build_server, format_page, format_search

_ITEM = {
    "rerank_score": 2.4,
    "title": "DeepSeek V4 model released",
    "url": "https://example.com/deepseek-v4",
    "snippet": "DeepSeek V4 is now available.",
    "summary": "DeepSeek has released the V4 model.",
    "content": "",
    "site_name": "Example News",
    "site_icon": None,
    "date": "2026-06-01T00:00:00+00:00",
    "authority": 3,
}


def _ok(data) -> httpx.Response:
    return httpx.Response(200, json=data)


def _error(status: int, message: str = "boom") -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "type": "x", "param": None, "code": "x"}})


async def _call(server: MCPServer, tool: str, args: dict):
    async with Client(server) as client:
        return await client.call_tool(tool, args)


def _text(result) -> str:
    return result.content[0].text


class _Slow(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json={})


class _SlowClose(DeepSeekClient):
    async def aclose(self) -> None:
        await asyncio.sleep(0.3)
        await super().aclose()


class _BadClose(DeepSeekClient):
    async def aclose(self) -> None:
        await super().aclose()
        raise RuntimeError("close boom")


def _broken_factory() -> DeepSeekClient:
    raise RuntimeError("factory boom")


@pytest.fixture
def server(make_client):
    """``server(*responses, **build_kwargs)``: a server whose client serves ``responses`` in order."""

    def factory(*responses: httpx.Response | Exception, **kwargs) -> MCPServer:
        return build_server(lambda: make_client(*responses), **kwargs)

    return factory


class TestTools:
    async def test_listing(self, server):
        async with Client(server(_ok({}))) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"deepseek_search", "deepseek_fetch"}
        for tool in tools.values():
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.open_world_hint is True
            assert tool.output_schema is None
        search = tools["deepseek_search"].input_schema["properties"]
        assert (search["count"]["minimum"], search["count"]["maximum"], search["count"]["default"]) == (1, 50, 10)
        assert "maxLength" not in search["query"]  # long queries are shortened by core, not rejected
        assert tools["deepseek_search"].input_schema["required"] == ["query"]
        fetch = tools["deepseek_fetch"].input_schema["properties"]["max_chars"]
        assert (fetch["minimum"], fetch["maximum"], fetch["default"]) == (1_000, 500_000, 50_000)


class TestSearch:
    async def test_results_formatted(self, server, recorder):
        second = {**_ITEM, "title": "Second", "url": "https://b.x"}
        result = await _call(server(_ok({"results": [_ITEM, second]})), "deepseek_search", {"query": "deepseek v4"})
        assert result.is_error is False
        assert result.structured_content is None
        text = _text(result)
        assert text.startswith("Results for 'deepseek v4': 2")
        assert "1. DeepSeek V4 model released\n   https://example.com/deepseek-v4" in text
        assert "[Example News · 2026-06-01 · relevance 2.4/3 · authority 3/4]" in text
        assert "2. Second" in text
        assert recorder.body() == {"query": "deepseek v4", "count": 10, "need_content": False}

    async def test_count_and_ori_question_forwarded(self, server, recorder):
        args = {"query": "q", "count": 3, "ori_question": "why is the sky blue?"}
        await _call(server(_ok({"results": []})), "deepseek_search", args)
        assert recorder.body()["count"] == 3
        assert recorder.body()["ori_question"] == "why is the sky blue?"

    async def test_count_out_of_range_rejected_before_request(self, server, recorder):
        for bad_count in (0, 99):
            result = await _call(server(_ok({"results": []})), "deepseek_search", {"query": "q", "count": bad_count})
            assert result.is_error is True
        assert recorder.requests == []

    async def test_ori_question_blank_omitted_and_overlong_truncated(self, server, recorder):
        await _call(server(_ok({"results": []})), "deepseek_search", {"query": "q", "ori_question": "   "})
        assert "ori_question" not in recorder.body()

        await _call(server(_ok({"results": []})), "deepseek_search", {"query": "q", "ori_question": "x" * 200})
        assert len(recorder.body()["ori_question"]) == 128

    async def test_slow_close_outside_deadline_keeps_search_result(self):
        srv = build_server(
            lambda: _SlowClose("sk-test", transport=httpx.MockTransport(lambda r: _ok({"results": [_ITEM]}))),
            search_deadline=0.1,
        )
        result = await _call(srv, "deepseek_search", {"query": "q"})
        assert result.is_error is False
        assert "DeepSeek V4 model released" in _text(result)

    async def test_close_failure_logs_warning_and_keeps_result(self, caplog):
        srv = build_server(
            lambda: _BadClose("sk-test", transport=httpx.MockTransport(lambda r: _ok({"results": [_ITEM]})))
        )
        with caplog.at_level(logging.WARNING, logger="hermes_deepseek_search.mcp_server"):
            result = await _call(srv, "deepseek_search", {"query": "q"})
        assert result.is_error is False
        assert "DeepSeek V4 model released" in _text(result)
        assert "closing the HTTP client failed" in caplog.text

    async def test_long_query_notice(self, server):
        result = await _call(server(_ok({"results": [_ITEM]})), "deepseek_search", {"query": " ".join(["word"] * 40)})
        assert "Query was longer than 128 characters and was shortened to:" in _text(result)

    async def test_empty_results_are_not_an_error(self, server):
        result = await _call(server(_ok({"results": []})), "deepseek_search", {"query": "nothing"})
        assert result.is_error is False
        assert _text(result) == "No results for 'nothing'."

    async def test_missing_key(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        result = await _call(build_server(), "deepseek_search", {"query": "q"})
        assert result.is_error is True
        assert "DEEPSEEK_API_KEY is not set." in _text(result)
        assert "-e DEEPSEEK_API_KEY=" in _text(result)

    async def test_api_error(self, server):
        result = await _call(server(_error(401, "Authentication Fails")), "deepseek_search", {"query": "q"})
        assert result.is_error is True
        assert "HTTP 401" in _text(result)

    async def test_blank_query(self, server, recorder):
        result = await _call(server(_ok({})), "deepseek_search", {"query": "   "})
        assert result.is_error is True
        assert "must not be empty" in _text(result)
        assert recorder.requests == []

    async def test_deadline(self):
        slow = build_server(lambda: DeepSeekClient("sk-test", transport=_Slow()), search_deadline=0.2)
        result = await _call(slow, "deepseek_search", {"query": "q"})
        assert "DeepSeek Search did not finish within 0.2s" in _text(result)

    async def test_unexpected_error(self, caplog):
        with caplog.at_level(logging.WARNING, logger="hermes_deepseek_search.mcp_server"):
            result = await _call(build_server(_broken_factory), "deepseek_search", {"query": "q"})
        assert result.is_error is True
        assert "DeepSeek search failed: factory boom" in _text(result)
        assert "factory boom" in caplog.text

    async def test_query_not_logged_at_info(self, server, caplog):
        with caplog.at_level(logging.INFO):
            await _call(server(_ok({"results": []})), "deepseek_search", {"query": "very private question"})
        assert "very private question" not in caplog.text


class TestFetch:
    async def test_page_cleaned(self, server, recorder):
        page = _ok({"title": "LP", "content": "\\# Radiofrequency\n\\- 60 min"})
        result = await _call(server(page), "deepseek_fetch", {"url": "https://a.example/lp"})
        assert result.is_error is False
        assert _text(result) == "# LP\nSource: https://a.example/lp\n\n# Radiofrequency\n- 60 min"
        assert recorder.body() == {"url": "https://a.example/lp"}

    async def test_truncated(self, server):
        args = {"url": "https://a.example", "max_chars": 1_000}
        result = await _call(server(_ok({"title": "T", "content": "x" * 5_000})), "deepseek_fetch", args)
        text = _text(result)
        assert "x" * 1_000 + "\n\n[Truncated: showing 1,000 of 5,000 characters." in text
        assert "x" * 1_001 not in text

    async def test_invalid_url_rejected_before_request(self, server, recorder):
        result = await _call(server(_ok({})), "deepseek_fetch", {"url": "ftp://a.example"})
        assert result.is_error is True
        assert recorder.requests == []

    async def test_not_found(self, server):
        result = await _call(server(_error(404, "no content")), "deepseek_fetch", {"url": "https://a.example"})
        assert result.is_error is True
        assert "HTTP 404" in _text(result)

    async def test_deadline(self):
        slow = build_server(lambda: DeepSeekClient("sk-test", transport=_Slow()), fetch_deadline=0.2)
        result = await _call(slow, "deepseek_fetch", {"url": "https://a.example"})
        assert "DeepSeek Fetch did not finish within 0.2s" in _text(result)

    async def test_unexpected_error(self):
        result = await _call(build_server(_broken_factory), "deepseek_fetch", {"url": "https://a.example"})
        assert "DeepSeek fetch failed: factory boom" in _text(result)

    async def test_missing_key(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        result = await _call(build_server(), "deepseek_fetch", {"url": "https://a.example"})
        assert result.is_error is True
        assert "DEEPSEEK_API_KEY is not set." in _text(result)

    async def test_max_chars_out_of_range_rejected(self, server, recorder):
        for bad in (999, 500_001):
            result = await _call(server(_ok({})), "deepseek_fetch", {"url": "https://a.example", "max_chars": bad})
            assert result.is_error is True
        assert recorder.requests == []

    async def test_empty_page_through_tool(self, server):
        result = await _call(
            server(_ok({"title": "   ", "content": "  "})), "deepseek_fetch", {"url": "https://a.example"}
        )
        assert result.is_error is False
        assert _text(result) == "# https://a.example\nSource: https://a.example\n\n(no extractable content)"


class TestSharedEnvClient:
    @staticmethod
    def _track_clients(monkeypatch, handler):
        orig_init = DeepSeekClient.__init__
        orig_aclose = DeepSeekClient.aclose
        created: list[DeepSeekClient] = []
        closed: list[DeepSeekClient] = []

        def tracking_init(self, api_key, **kwargs):
            orig_init(self, api_key, transport=handler, **kwargs)
            created.append(self)

        async def tracking_aclose(self):
            closed.append(self)
            await orig_aclose(self)

        monkeypatch.setattr(DeepSeekClient, "__init__", tracking_init)
        monkeypatch.setattr(DeepSeekClient, "aclose", tracking_aclose)
        return created, closed

    async def test_reuses_client_rotates_on_env_change_and_closes_on_shutdown(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/tools/search":
                return _ok({"results": [_ITEM]})
            return _ok({"title": "Page", "content": "Body"})

        created, closed = self._track_clients(monkeypatch, httpx.MockTransport(handler))
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-one")
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

        async with Client(build_server()) as client:
            r1 = await client.call_tool("deepseek_search", {"query": "a"})
            r2 = await client.call_tool("deepseek_fetch", {"url": "https://a.example"})
            assert r1.is_error is False and r2.is_error is False
            assert len(created) == 1
            assert closed == []

            # Changing DEEPSEEK_API_KEY closes old client and opens a fresh one
            monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-two")
            await client.call_tool("deepseek_search", {"query": "b"})
            assert len(created) == 2
            assert closed == [created[0]]

            # Changing DEEPSEEK_BASE_URL rotates again
            monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.example")
            await client.call_tool("deepseek_search", {"query": "c"})
            assert len(created) == 3
            assert created[2]._base_url == "https://proxy.example"
            assert closed == [created[0], created[1]]

            # Invalid DEEPSEEK_BASE_URL retires/closes previous client and returns a clean ToolError
            monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://insecure.example")
            bad = await client.call_tool("deepseek_search", {"query": "d"})
            assert bad.is_error is True
            assert "https://" in _text(bad)
            assert closed == [created[0], created[1], created[2]]

            # Valid config afterward creates a fresh client closed on shutdown
            monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
            ok = await client.call_tool("deepseek_search", {"query": "e"})
            assert ok.is_error is False
            assert len(created) == 4

        assert closed == [created[0], created[1], created[2], created[3]]

    async def test_concurrent_env_rotation_does_not_close_inflight_client(self, monkeypatch):
        first_started = asyncio.Event()
        proceed = asyncio.Event()

        class StagedTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                if request.headers["authorization"] == "Bearer sk-one":
                    first_started.set()
                    await proceed.wait()
                return _ok({"results": [_ITEM]})

        created, closed = self._track_clients(monkeypatch, StagedTransport())
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-one")
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

        async with Client(build_server()) as client:
            t1 = asyncio.create_task(client.call_tool("deepseek_search", {"query": "first"}))
            await first_started.wait()

            # Rotate key while first call is suspended mid-request
            monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-two")
            r2 = await client.call_tool("deepseek_search", {"query": "second"})
            assert r2.is_error is False
            assert len(created) == 2
            assert closed == []  # first client stays open while t1 holds its lease

            proceed.set()
            r1 = await t1
            assert r1.is_error is False
            assert closed == [created[0]]

        assert closed == [created[0], created[1]]

    async def test_direct_call_without_lifespan_closes_client_and_never_leaks(self, monkeypatch):
        transport = httpx.MockTransport(lambda _r: _ok({"results": [_ITEM]}))
        created, closed = self._track_clients(monkeypatch, transport)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-direct")
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

        res = await build_server().call_tool("deepseek_search", {"query": "direct"})
        assert res.is_error is False
        assert len(created) == 1
        assert closed == [created[0]]

    async def test_overlapping_lifespans_and_rotation_aclose_failure(self, monkeypatch, caplog):
        transport = httpx.MockTransport(lambda _r: _ok({"results": [_ITEM]}))
        orig_init = DeepSeekClient.__init__
        orig_aclose = DeepSeekClient.aclose
        created: list[DeepSeekClient] = []
        closed: list[DeepSeekClient] = []

        def tracking_init(self, api_key, **kwargs):
            orig_init(self, api_key, transport=transport, **kwargs)
            created.append(self)

        async def flaky_aclose(self):
            closed.append(self)
            await orig_aclose(self)
            if len(closed) == 1:
                raise RuntimeError("close boom")

        monkeypatch.setattr(DeepSeekClient, "__init__", tracking_init)
        monkeypatch.setattr(DeepSeekClient, "aclose", flaky_aclose)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-one")
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

        srv = build_server()
        async with Client(srv) as c1:
            await c1.call_tool("deepseek_search", {"query": "a"})
            async with Client(srv) as c2:
                await c2.call_tool("deepseek_search", {"query": "b"})
                assert len(created) == 1
                assert closed == []
            # Exiting c2 leaves c1's outer lifespan open
            assert closed == []

            # Rotation logs warning when flaky_aclose raises, but call still succeeds
            monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-two")
            with caplog.at_level(logging.WARNING, logger="hermes_deepseek_search.mcp_server"):
                r = await c1.call_tool("deepseek_search", {"query": "c"})
            assert r.is_error is False
            assert "closing the HTTP client failed" in caplog.text
            assert closed == [created[0]]

        assert closed == [created[0], created[1]]

    async def test_lifespan_exit_waits_for_active_lease_before_closing(self, monkeypatch):
        transport = httpx.MockTransport(lambda _r: _ok({"results": [_ITEM]}))
        created, closed = self._track_clients(monkeypatch, transport)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-lease")
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

        shared = mcp_server._SharedEnvClient()
        await shared.enter_lifespan()
        async with shared.acquire() as client:
            await shared.exit_lifespan()
            assert client._closed is False
            assert closed == []
        assert created == [client]
        assert closed == [client]


class TestFormatters:
    def test_search_without_metadata_body(self):
        bare = SearchResult.from_api({"title": "T", "url": "https://t.x", "rerank_score": 1.0, "authority": -1})
        assert format_search(SearchResponse(query="q", query_truncated=False, results=[bare])) == (
            "Results for 'q': 1\n\n1. T\n   https://t.x\n   [relevance 1.0/3]"
        )

    def test_search_multiline_description_indented(self):
        item = SearchResult.from_api(_ITEM)
        text = format_search(SearchResponse(query="q", query_truncated=True, results=[item]))
        assert text.splitlines()[1] == "Query was longer than 128 characters and was shortened to: 'q'"
        assert "   DeepSeek has released the V4 model.\n   [Example News" in text

    def test_page_empty_content(self):
        assert format_page(FetchResult(url="https://a.x", title="", content="  "), 1_000) == (
            "# https://a.x\nSource: https://a.x\n\n(no extractable content)"
        )

    def test_page_at_max_chars_omits_increase_hint(self):
        text = format_page(FetchResult(url="https://a.x", title="  ", content="z" * 500_005), 500_000)
        assert text.startswith("# https://a.x\nSource: https://a.x\n\n")
        assert "[Truncated: showing 500,000 of 500,005 characters.]" in text
        assert "larger max_chars" not in text

    def test_page_exactly_max_chars_not_truncated(self):
        text = format_page(FetchResult(url="https://a.x", title="T", content="y" * 1_000), 1_000)
        assert text.endswith("y" * 1_000)
        assert "Truncated" not in text


class TestMain:
    def test_version(self, capsys):
        with pytest.raises(SystemExit) as info:
            mcp_server.main(["--version"])
        assert info.value.code == 0
        assert __version__ in capsys.readouterr().out

    def test_missing_extra(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "mcp.server", None)
        assert mcp_server.main([]) == 2
        out = capsys.readouterr()
        assert "hermes-deepseek-search[mcp]" in out.err
        assert out.out == ""  # stdout belongs to the protocol

    def test_other_import_error_propagates(self, monkeypatch):
        def broken(*args, **kwargs):
            raise ModuleNotFoundError("No module named 'pydanticx'", name="pydanticx")

        monkeypatch.setattr(mcp_server, "build_server", broken)
        with pytest.raises(ModuleNotFoundError):
            mcp_server.main([])

    def test_runs_stdio_and_configures_stderr_logging(self, monkeypatch):
        runs = []
        monkeypatch.setattr(MCPServer, "run", lambda self, *args, **kwargs: runs.append((self.name, args, kwargs)))
        root = logging.getLogger()
        old_handlers = list(root.handlers)
        old_level = root.level
        try:
            assert mcp_server.main([]) == 0
            assert runs == [("deepseek-search", (), {})]
            assert root.level == logging.INFO
            assert len(root.handlers) == 1
            handler = root.handlers[0]
            assert isinstance(handler, logging.StreamHandler)
            assert handler.stream is sys.stderr
            assert handler.formatter is not None
            assert handler.formatter._fmt == "%(levelname)s %(name)s: %(message)s"
        finally:
            for h in list(root.handlers):
                if h not in old_handlers:
                    root.removeHandler(h)
                    h.close()
            for h in old_handlers:
                if h not in root.handlers:
                    root.addHandler(h)
            root.setLevel(old_level)
