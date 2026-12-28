"""Offline fakes: HAF AI from recorded testapi responses, and a scripted model."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from haf_ai_ui.ask import Asker
from haf_ai_ui.hafai import HafAiClient
from haf_ai_ui.model import ToolUse, Turn
from haf_ai_ui.pricing import Usage
from haf_ai_ui.spend import SpendLedger

FIXTURES = Path(__file__).parent / "fixtures"
FRONTEND = "https://hive.blog"


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


@dataclass
class FakeHafAi:
    """Serves tools/list and tools/call like HAF AI. `down` makes every call fail with 503."""

    down: bool = False
    sse: bool = False
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    override: dict[str, dict[str, Any]] = field(default_factory=dict)
    # X-Real-IP of each tools/call (None: not sent).
    real_ips: list[str | None] = field(default_factory=list)
    list_real_ips: list[str | None] = field(default_factory=list)
    # User-Agent of every request.
    agents: list[str | None] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            return httpx.Response(503, text="down")
        msg = json.loads(request.content)
        self.agents.append(request.headers.get("user-agent"))
        if msg["method"] == "tools/list":
            self.list_real_ips.append(request.headers.get("x-real-ip"))
            body = fixture("tools_list")
        else:
            name, args = msg["params"]["name"], msg["params"]["arguments"]
            self.calls.append((name, args))
            self.real_ips.append(request.headers.get("x-real-ip"))
            if name in self.override:
                body = {"jsonrpc": "2.0", "id": msg["id"], "result": self.override[name]}
            elif (FIXTURES / f"{name}.json").exists():
                body = fixture(name)
            else:
                body = {"jsonrpc": "2.0", "id": msg["id"], "result": {
                    "content": [], "isError": True,
                    "structuredContent": {"error": {"code": "not_found", "message": "nothing here"}}}}
        body = {**body, "id": msg["id"]}
        if self.sse:
            return httpx.Response(200, text=f"event: message\ndata: {json.dumps(body)}\n\n",
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=body)

    def client(self) -> HafAiClient:
        return HafAiClient("https://node.example/haf-ai-api/mcp",
                           httpx.AsyncClient(transport=httpx.MockTransport(self.handler)))


def tool_turn(*uses: tuple[str, dict[str, Any]], usage: Usage | None = None, model: str = "scripted") -> Turn:
    tool_uses = [ToolUse(f"t{i}", name, args) for i, (name, args) in enumerate(uses)]
    content = [{"type": "tool_use", "id": u.id, "name": u.name, "input": u.input} for u in tool_uses]
    return Turn(content, [], tool_uses, "tool_use", [(usage or Usage(1000, 100), model)])


def text_turn(text: str, *, stop: str = "end_turn", usage: Usage | None = None, model: str = "scripted") -> Turn:
    return Turn([{"type": "text", "text": text}], [text], [], stop, [(usage or Usage(1000, 100), model)])


@dataclass
class ScriptedModel:
    """Plays back turns in order; a callable step gets the messages so far."""

    script: list[Turn | Callable[[list[dict[str, Any]]], Turn]]
    kind: str = "scripted"
    model_id: str = "fake"
    uses_fallbacks: bool = False
    seen: list[list[dict[str, Any]]] = field(default_factory=list)
    systems: list[str] = field(default_factory=list)

    async def turn(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                   on_text: Any = None) -> Turn:
        self.systems.append(system)
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        step = self.script.pop(0)
        turn = step(messages) if callable(step) else step
        if on_text is not None and turn.texts:
            text = "\n".join(turn.texts)
            for end in range(1, len(text) + 1):  # a character at a time: every place it could be cut
                on_text([text[:end]])
        return turn


def make_asker(model: Any, hafai: FakeHafAi | None = None, *, cap: float = 3.0, ledger: SpendLedger | None = None,
               max_rounds: int = 4, max_tool_calls: int = 6) -> Asker:
    return Asker(model, (hafai or FakeHafAi()).client(), ledger or SpendLedger(cap, None), FRONTEND,
                 max_rounds=max_rounds, max_tool_calls=max_tool_calls, max_tokens=2048)


@pytest.fixture
def hafai() -> FakeHafAi:
    return FakeHafAi()
