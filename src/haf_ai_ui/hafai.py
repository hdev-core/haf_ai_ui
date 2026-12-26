"""A small client for HAF AI's MCP endpoint (Streamable HTTP, stateless, plain JSON-RPC)."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"
MAX_RESPONSE_BYTES = 2_000_000
# The whole call, not each read: a server that drips bytes cannot hold a request slot for long.
CALL_DEADLINE_S = 45.0
HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "MCP-Protocol-Version": PROTOCOL_VERSION,
    # HAF AI maps it to its `haf-ai-ui` client tag, so calls and clicks from this page are
    # counted under one name.
    "User-Agent": "haf-ai-ui (+https://github.com/hdev-core/haf_ai_ui)",
}


class HafAiUnavailable(Exception):
    """HAF AI did not answer usably. The message is safe to log, never shown to visitors."""


def _sse_messages(text: str) -> list[Any]:
    """The JSON messages in an event stream: events split on blank lines, data lines joined."""
    messages = []
    for event in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(line[5:].removeprefix(" ") for line in event.split("\n") if line.startswith("data:"))
        if data.strip():
            try:
                messages.append(json.loads(data))
            except (ValueError, RecursionError):
                continue
    return messages


def _answer(messages: list[Any], request_id: object) -> dict[str, Any] | None:
    """The answer to this request, skipping notifications and anything else in the stream."""
    return next((m for m in messages if isinstance(m, dict) and m.get("id") == request_id), None)


def _text(result: dict[str, Any]) -> str:
    content = result.get("content")
    parts = content if isinstance(content, list) else []
    return " ".join(p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str))


def _sdk_message(text: str) -> str:
    """The MCP SDK's validation text for the model: without its help links (pydantic's
    "For further information visit https://errors.pydantic.dev/..."), capped."""
    text = _HELP_LINK.sub("", text)
    return _URL.sub("", text).strip()[:500]


_HELP_LINK = re.compile(r"\s*For further information visit \S+")
_URL = re.compile(r"https?://\S+")


class HafAiClient:
    def __init__(self, url: str, http: httpx.AsyncClient):
        self._url = url
        self._http = http
        self._ids = itertools.count(1)

    async def _post(self, body: dict[str, Any], headers: dict[str, str]) -> tuple[str, bytes]:
        async with self._http.stream("POST", self._url, headers=headers, json=body) as response:
            if response.status_code != 200:
                raise HafAiUnavailable(f"{body['method']}: HTTP {response.status_code}")
            content_type = response.headers.get("content-type", "")
            sse = "text/event-stream" in content_type.lower()
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise HafAiUnavailable(f"{body['method']}: response too large")
                chunks.append(chunk)
                # A server may keep an event stream open after answering: stop at the answer.
                if sse and b"\n\n" in chunk.replace(b"\r\n", b"\n") and _answer(
                        _sse_messages(b"".join(chunks).decode("utf-8", errors="replace")), body["id"]):
                    break
            return content_type, b"".join(chunks)

    async def _rpc(self, method: str, params: dict[str, Any], visitor: str | None = None) -> dict[str, Any]:
        request_id = next(self._ids)
        body = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        try:
            headers = HEADERS if visitor is None else {**HEADERS, "X-Real-IP": visitor}
            content_type, raw = await asyncio.wait_for(self._post(body, headers), CALL_DEADLINE_S)
        except (httpx.HTTPError, TimeoutError) as e:
            raise HafAiUnavailable(f"{method}: {type(e).__name__}") from None
        text = raw.decode("utf-8", errors="replace")
        if "text/event-stream" in content_type.lower():
            candidates = _sse_messages(text)
        else:
            try:
                candidates = [json.loads(text)]
            except (ValueError, RecursionError):
                raise HafAiUnavailable(f"{method}: not JSON") from None
        message = _answer(candidates, request_id)
        result = message.get("result") if message else None
        if not isinstance(result, dict):
            raise HafAiUnavailable(f"{method}: no result")
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        tools = (await self._rpc("tools/list", {})).get("tools")
        if not isinstance(tools, list):
            raise HafAiUnavailable("tools/list: no tools")
        return [t for t in tools if isinstance(t, dict)]

    async def call_tool(
        self, name: str, arguments: dict[str, Any], visitor: str | None = None
    ) -> tuple[bool, dict[str, Any]]:
        """(is_error, structured result). A tool error is a normal answer, not an exception.
        `visitor`: the visitor's address, sent as X-Real-IP."""
        result = await self._rpc("tools/call", {"name": name, "arguments": arguments}, visitor)
        data = result.get("structuredContent")
        if not isinstance(data, dict) and result.get("isError"):
            text = _text(result)
            if text.startswith("Unknown tool"):  # HAF AI no longer has it: the tool list is stale
                raise HafAiUnavailable(f"{name}: unknown tool")
            # The MCP SDK's own errors (arguments failing the input schema) carry text only: an
            # invalid argument, for the model to correct, not an outage.
            return True, {"error": {"code": "invalid_argument", "message": _sdk_message(text)}}
        if not isinstance(data, dict):
            raise HafAiUnavailable(f"{name}: no structured result")
        return bool(result.get("isError")), data
