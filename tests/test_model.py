"""The Anthropic adapter's real request, captured offline, and the key file rules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx2
import pytest

from haf_ai_ui.model import FALLBACK_BETA, AnthropicModel, KeyFileError, ModelError, check_environment, load_api_key

KEY = "sk-ant-test-" + "k" * 40


def response(content: list[dict[str, Any]], stop: str = "end_turn", model: str = "claude-opus-5-5") -> dict[str, Any]:
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": content,
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 80, "cache_read_input_tokens": 900,
                  "cache_creation_input_tokens": 0},
    }


def events(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The message as the API streams it: text in two pieces, the final usage in message_delta."""
    out: list[dict[str, Any]] = [{"type": "message_start", "message": {
        **body, "content": [], "stop_reason": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}]
    for i, block in enumerate(body["content"]):
        deltas: list[dict[str, Any]] = []
        start = block
        if block["type"] == "text":
            start, half = {**block, "text": ""}, len(block["text"]) // 2
            deltas = [{"type": "text_delta", "text": t} for t in (block["text"][:half], block["text"][half:])]
        elif block["type"] == "tool_use":
            start = {**block, "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        elif block["type"] == "thinking":
            start = {**block, "signature": ""}
            deltas = [{"type": "signature_delta", "signature": block["signature"]}]
        out.append({"type": "content_block_start", "index": i, "content_block": start})
        out += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        out.append({"type": "content_block_stop", "index": i})
    out.append({"type": "message_delta", "usage": body["usage"],
                "delta": {"stop_reason": body["stop_reason"], "stop_sequence": None}})
    return [*out, {"type": "message_stop"}]


def stream(events: list[dict[str, Any]]) -> httpx2.Response:
    text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})


def model_answering(events: list[dict[str, Any]]) -> AnthropicModel:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: stream(events)))
    return AnthropicModel(KEY, "claude-opus-5-5", "medium", 2048, http_client=http)


class Capture:
    def __init__(self, status: int = 200, body: dict[str, Any] | None = None):
        self.requests: list[httpx2.Request] = []
        self.status = status
        self.body = body or response([{"type": "text", "text": "hi [1]"}])

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return stream(events(self.body)) if self.status == 200 else httpx2.Response(self.status, json=self.body)

    def model(self, model_id: str = "claude-opus-5-5") -> AnthropicModel:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self))
        return AnthropicModel(KEY, model_id, "medium", 2048, http_client=http)


TOOLS = [{"name": "search_posts", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
MESSAGES = [{"role": "user", "content": "q?"}]


async def test_request_shape_for_opus() -> None:
    cap = Capture()
    turn = await cap.model().turn("SYS", TOOLS, MESSAGES)
    req = cap.requests[0]
    body = json.loads(req.content)
    assert req.url.path == "/v1/messages"
    # SDK 2.x sends the key as a bearer token.
    assert req.headers.get("x-api-key") == KEY or req.headers.get("authorization") == f"Bearer {KEY}"
    assert FALLBACK_BETA in req.headers["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 2048
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "medium"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["stream"] is True
    assert body["system"] == "SYS" and body["tools"] == TOOLS and body["messages"] == MESSAGES
    assert "thinking" not in body and "tool_choice" not in body  # forced tool_choice is a 400 on 5.5
    assert turn.texts == ["hi [1]"] and turn.stop_reason == "end_turn"
    [(usage, model)] = turn.usage
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (1200, 80, 900)
    assert model == "claude-opus-5-5"


async def test_haiku_gets_no_fallbacks() -> None:
    cap = Capture(body=response([{"type": "text", "text": "x"}], model="claude-haiku-5-5"))
    await cap.model("claude-haiku-5-5").turn("SYS", TOOLS, MESSAGES)
    body = json.loads(cap.requests[0].content)
    assert "fallbacks" not in body
    assert FALLBACK_BETA not in cap.requests[0].headers.get("anthropic-beta", "")


async def test_tool_use_and_content_round_trip() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "tu_1", "name": "search_posts", "input": {"query": "rc"}},
    ]
    cap = Capture(body=response(content, stop="tool_use"))
    model = cap.model()
    turn = await model.turn("SYS", TOOLS, MESSAGES)
    assert [(u.id, u.name, u.input) for u in turn.tool_uses] == [("tu_1", "search_posts", {"query": "rc"})]
    # The returned blocks go back unchanged on the next call, thinking included.
    follow = [*MESSAGES, {"role": "assistant", "content": turn.content},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "{}"}]}]
    await model.turn("SYS", TOOLS, follow)
    sent = json.loads(cap.requests[1].content)["messages"][1]["content"]
    assert sent[0]["type"] == "thinking" and sent[0]["signature"] == "sig"
    assert sent[1]["id"] == "tu_1"


async def test_api_errors_become_model_errors_without_details() -> None:
    cap = Capture(status=401, body={"type": "error", "error": {"type": "authentication_error",
                                                              "message": f"bad key {KEY}"}})
    with pytest.raises(ModelError) as e:
        await cap.model().turn("SYS", TOOLS, MESSAGES)
    assert KEY not in str(e.value) and "401" in str(e.value)


def test_repr_hides_the_key() -> None:
    assert KEY not in repr(Capture().model())


def test_key_file_rules(tmp_path: Path) -> None:
    path = tmp_path / "key"
    with pytest.raises(KeyFileError, match="missing"):
        load_api_key(str(path))
    path.write_text(KEY + "\n")
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(KeyFileError, match="readable by others"):
            load_api_key(str(path))
        path.chmod(0o600)
    assert load_api_key(str(path)) == KEY
    for bad in ("", "short", f"{KEY} {KEY}", f"{KEY}\n{KEY}"):
        path.write_text(bad)
        with pytest.raises(KeyFileError) as e:
            load_api_key(str(path))
        assert KEY not in str(e.value)


async def test_fallback_turn_reports_each_attempt() -> None:
    body = response([{"type": "text", "text": "x"}], model="claude-opus-4-8")
    body["usage"]["iterations"] = [
        {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 1500,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1000, "output_tokens": 500,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    ]
    turn = await Capture(body=body).model().turn("SYS", TOOLS, MESSAGES)
    assert [(u.output_tokens, m) for u, m in turn.usage] == [(1500, "claude-opus-5-5"), (500, "claude-opus-4-8")]


async def test_no_sdk_retries_and_timeouts_may_be_billed() -> None:
    cap = Capture(status=529, body={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    with pytest.raises(ModelError) as e:
        await cap.model().turn("SYS", TOOLS, MESSAGES)
    assert len(cap.requests) == 1 and not e.value.maybe_billed

    calls: list[httpx2.Request] = []

    def slow(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        raise httpx2.ReadTimeout("slow", request=request)

    model = AnthropicModel(KEY, "claude-opus-5-5", "medium", 2048,
                           http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(slow)))
    with pytest.raises(ModelError) as e:
        await model.turn("SYS", TOOLS, MESSAGES)
    assert e.value.maybe_billed and len(calls) == 1


async def test_base_url_is_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://attacker.example")
    cap = Capture()
    await cap.model().turn("SYS", TOOLS, MESSAGES)
    assert cap.requests[0].url.host == "api.anthropic.com"


def test_stray_anthropic_variables_stop_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    check_environment()
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-evil: 1")
    with pytest.raises(KeyFileError, match="ANTHROPIC_CUSTOM_HEADERS"):
        check_environment()


async def test_a_lost_connection_may_be_billed() -> None:
    def drop(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.RemoteProtocolError("closed mid-response", request=request)

    model = AnthropicModel(KEY, "claude-opus-5-5", "medium", 2048,
                           http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(drop)))
    with pytest.raises(ModelError) as e:
        await model.turn("SYS", TOOLS, MESSAGES)
    assert e.value.maybe_billed


async def test_text_is_reported_as_it_grows() -> None:
    seen: list[list[str]] = []
    cap = Capture(body=response([{"type": "text", "text": "one."}, {"type": "text", "text": "two."}]))
    turn = await cap.model().turn("SYS", TOOLS, MESSAGES, seen.append)
    assert seen == [["on"], ["one."], ["one.", "tw"], ["one.", "two."]] and turn.texts == ["one.", "two."]


async def test_a_declined_part_leaves_only_its_text() -> None:
    fallback = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}}
    turn = await Capture(body=response([
        fallback,  # an earlier switch, before any output
        {"type": "thinking", "thinking": "", "signature": "declined"},
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "declined", "name": "search_posts", "input": {}},
        fallback,
        {"type": "thinking", "thinking": "", "signature": "served"},
        {"type": "tool_use", "id": "served", "name": "search_posts", "input": {"query": "rc"}},
    ], stop="tool_use")).model().turn("SYS", TOOLS, MESSAGES)
    assert [b.type for b in turn.content] == ["fallback", "text", "fallback", "thinking", "tool_use"]
    assert [u.id for u in turn.tool_uses] == ["served"] and turn.texts == ["Let me look."]


@pytest.mark.parametrize("ending", [
    [],  # closed without the final usage
    [{"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}],
])
async def test_a_stream_that_breaks_off_may_be_billed(ending: list[dict[str, Any]]) -> None:
    whole = events(response([{"type": "text", "text": "hi [1]"}]))
    with pytest.raises(ModelError) as e:
        await model_answering(whole[:-2] + ending).turn("SYS", TOOLS, MESSAGES)
    assert e.value.maybe_billed
