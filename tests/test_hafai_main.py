"""The HAF AI client's failure paths, and startup."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from haf_ai_ui import __main__ as main_mod
from haf_ai_ui.config import Settings
from haf_ai_ui.hafai import MAX_RESPONSE_BYTES, HafAiClient, HafAiUnavailable
from haf_ai_ui.model import AnthropicModel, FakeModel


def client_for(handler: object) -> HafAiClient:
    return HafAiClient("https://node.example/mcp", httpx.AsyncClient(transport=httpx.MockTransport(handler)))  # type: ignore[arg-type]


async def test_an_oversized_response_is_refused() -> None:
    from haf_ai_ui.hafai import MAX_RESPONSE_BYTES as cap

    big = lambda request: httpx.Response(200, content=b"x" * (cap + 10))  # noqa: E731
    with pytest.raises(HafAiUnavailable, match="too large"):
        await client_for(big).list_tools()


async def test_an_open_event_stream_returns_at_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from haf_ai_ui import hafai

    monkeypatch.setattr(hafai, "CALL_DEADLINE_S", 1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        rid = json.loads(request.content)["id"]
        message = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "x"}]}})

        class Open(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                yield f"event: message\ndata: {message}\n\n".encode()
                while True:  # never closes
                    await asyncio.sleep(0.05)
                    yield b": keepalive\n\n"

        return httpx.Response(200, stream=Open(), headers={"content-type": "text/event-stream"})

    assert await client_for(handler).list_tools() == [{"name": "x"}]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="x"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "m"}}),
        httpx.Response(200, json=[1]),
        httpx.Response(200, json={"result": {"tools": "no"}}),
        httpx.Response(200, content=b" " * (MAX_RESPONSE_BYTES + 1)),
    ],
)
async def test_unusable_answers_raise(response: httpx.Response) -> None:
    with pytest.raises(HafAiUnavailable):
        await client_for(lambda request: response).list_tools()


def answering(result: object, *, sse: str | None = None) -> object:
    """A handler that answers with `result` under the request's own id."""
    def handler(request: httpx.Request) -> httpx.Response:
        rid = json.loads(request.content)["id"]
        message = json.dumps({"jsonrpc": "2.0", "id": rid, "result": result})
        if sse is None:
            return httpx.Response(200, text=message, headers={"content-type": "application/json"})
        return httpx.Response(200, text=sse.replace("MESSAGE", message), headers={"content-type": "text/event-stream"})
    return handler


async def test_connection_error_and_missing_structured_content() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(HafAiUnavailable, match="ConnectError"):
        await client_for(refuse).call_tool("search_posts", {})
    with pytest.raises(HafAiUnavailable, match="no structured result"):
        await client_for(answering({"content": []})).call_tool("search_posts", {})


async def test_answer_must_carry_the_request_id() -> None:
    other = lambda request: httpx.Response(200, json={"jsonrpc": "2.0", "id": 999, "result": {"tools": []}})  # noqa: E731
    with pytest.raises(HafAiUnavailable, match="no result"):
        await client_for(other).list_tools()


@pytest.mark.parametrize(
    "stream",
    [
        "event: message\ndata: MESSAGE\n\n",
        "id: 7\nretry: 100\n: comment\ndata: MESSAGE\n\n",
        'data: {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}\n\ndata: MESSAGE\n\n',
        "event: message\r\ndata: MESSAGE\r\n\r\n",
    ],
)
async def test_event_streams_are_parsed(stream: str) -> None:
    tools = await client_for(answering({"tools": [{"name": "x"}]}, sse=stream)).list_tools()
    assert tools == [{"name": "x"}]


async def test_request_is_plain_json_rpc() -> None:
    seen: list[httpx.Request] = []
    inner = answering({"isError": False, "structuredContent": {"posts": []}})

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return inner(request)  # type: ignore[operator]

    is_error, data = await client_for(record).call_tool("search_posts", {"query": "q"})
    body = json.loads(seen[0].content)
    assert (is_error, data) == (False, {"posts": []})
    assert body["method"] == "tools/call" and body["params"] == {"name": "search_posts", "arguments": {"query": "q"}}
    assert "text/event-stream" in seen[0].headers["accept"]


async def test_a_dripping_server_hits_the_call_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from haf_ai_ui import hafai

    monkeypatch.setattr(hafai, "CALL_DEADLINE_S", 0.2)

    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            while True:
                await asyncio.sleep(0.05)
                yield b" "

    slow = lambda request: httpx.Response(200, stream=Drip())  # noqa: E731
    with pytest.raises(HafAiUnavailable, match="TimeoutError"):
        await client_for(slow).list_tools()


async def test_build_fake_and_anthropic(tmp_path: Path) -> None:
    asker, http = main_mod.build(Settings(state_dir=str(tmp_path), hafai_calls_per_min=2, hafai_searches_per_min=1))
    assert isinstance(asker.model, FakeModel)
    budget = asker.call_budget
    assert budget is not None and budget.take(search=True) and not budget.take(search=True)
    assert budget.take(search=False) and not budget.take(search=False)
    await http.aclose()
    key = tmp_path / "key"
    key.write_text("sk-ant-test-" + "k" * 40)
    key.chmod(0o600)
    asker, http = main_mod.build(Settings(model="anthropic", key_file=str(key), state_dir=str(tmp_path)))
    assert isinstance(asker.model, AnthropicModel)
    await http.aclose()


def test_missing_key_file_stops_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("HAF_AI_UI_MODEL", "anthropic")
    monkeypatch.setenv("HAF_AI_UI_ANTHROPIC_KEY_FILE", str(tmp_path / "absent"))
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda *a, **k: pytest.fail("must not start"))
    with pytest.raises(SystemExit) as e:
        main_mod.main([])
    assert e.value.code == 2 and "missing" in capsys.readouterr().err


def test_main_runs_uvicorn_without_access_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HAF_AI_UI_STATE_DIR", str(tmp_path))
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda app, **k: calls.append(k))
    main_mod.main(["--port", "9999"])
    assert calls[0]["port"] == 9999 and calls[0]["access_log"] is False and calls[0]["proxy_headers"] is False


async def test_built_asker_links_to_the_configured_front_end(tmp_path: Path) -> None:
    from conftest import FakeHafAi

    asker, http = main_mod.build(Settings(frontend_url="https://front.example", state_dir=str(tmp_path)))
    await http.aclose()
    asker.hafai = FakeHafAi().client()
    outcome = await asker.ask("resource credits")
    assert outcome.sources and all(s["link"].startswith("https://front.example/@") for s in outcome.sources)


def test_unwritable_state_dir_stops_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("HAF_AI_UI_STATE_DIR", str(blocker / "state"))
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda *a, **k: pytest.fail("must not start"))
    with pytest.raises(SystemExit) as e:
        main_mod.main([])
    assert e.value.code == 2 and "not writable" in capsys.readouterr().err


async def test_an_sdk_error_without_structured_content_is_an_invalid_argument() -> None:
    text = ("Input validation error: 'x' is not valid\n  Input should be a valid list "
            "[type=list_type]\n    For further information visit https://errors.pydantic.dev/2.14/v/list_type")
    result = {"content": [{"type": "text", "text": text}], "isError": True}
    is_error, data = await client_for(answering(result)).call_tool("search_posts", {"sort": "x"})
    assert is_error and data == {"error": {"code": "invalid_argument", "message": (
        "Input validation error: 'x' is not valid\n  Input should be a valid list [type=list_type]")}}


async def test_an_unknown_tool_is_an_outage_not_an_invalid_argument() -> None:
    result = {"content": [{"type": "text", "text": "Unknown tool: get_posts"}], "isError": True}
    with pytest.raises(HafAiUnavailable):
        await client_for(answering(result)).call_tool("get_posts", {})
