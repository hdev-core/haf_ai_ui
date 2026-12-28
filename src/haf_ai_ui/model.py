"""The model behind the answers: Claude through the official SDK, or a fake one that costs nothing.

The API key is read from a file (a Docker secret in deployment), never from the environment or
the repo, and it never reaches the browser: the page talks only to this server.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import anthropic

from .pricing import FALLBACK_MODELS, Usage

if TYPE_CHECKING:
    import httpx2

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ModelError(Exception):
    """The model could not be reached or answered with an error. The message names only the kind.

    maybe_billed: the request may have run (a timeout), so its cost bound is charged, not released.
    """

    def __init__(self, message: str, *, maybe_billed: bool = False):
        super().__init__(message)
        self.maybe_billed = maybe_billed


class KeyFileError(Exception):
    """The API key file is missing or unusable. The message never contains the key."""


@dataclass(frozen=True)
class ToolUse:
    id: str
    name: str
    input: Any


@dataclass
class Turn:
    # The assistant content exactly as returned, to send back on the next call (thinking included).
    content: list[Any]
    texts: list[str]
    tool_uses: list[ToolUse]
    stop_reason: str
    # (usage, model) per billed attempt: with a server-side fallback, the declined attempt too.
    usage: list[tuple[Usage, str]]


class ModelClient(Protocol):
    kind: str
    model_id: str
    uses_fallbacks: bool

    async def turn(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> Turn: ...


def load_api_key(path: str) -> str:
    """Read the key from a file that only its owner can read."""
    p = Path(path)
    try:
        info = p.stat()
    except OSError:
        raise KeyFileError(f"API key file {path} is missing") from None
    if os.name == "posix" and info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise KeyFileError(f"API key file {path} is readable by others: chmod 600 it")
    try:
        key = p.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        raise KeyFileError(f"API key file {path} cannot be read") from None
    if not 20 <= len(key) <= 500 or any(c.isspace() for c in key):
        raise KeyFileError(f"API key file {path} does not hold one key")
    return key


API_BASE_URL = "https://api.anthropic.com"


def check_environment() -> None:
    """The SDK still reads ANTHROPIC_BASE_URL and ANTHROPIC_CUSTOM_HEADERS when given a key: a stray
    one could send the key elsewhere or change requests. Refuse to start with any of them set."""
    stray = sorted(k for k in os.environ if k.upper().startswith("ANTHROPIC_"))
    if stray:
        raise KeyFileError(f"unset {', '.join(stray)}: this service takes its key only from the key file")


class AnthropicModel:
    kind = "anthropic"

    def __init__(
        self,
        api_key: str,
        model_id: str,
        effort: str,
        max_tokens: int,
        http_client: httpx2.AsyncClient | None = None,
    ):
        self.model_id = model_id
        self.uses_fallbacks = model_id in FALLBACK_MODELS
        self._effort = effort
        self._max_tokens = max_tokens
        # Key and base URL explicit: no environment variable or local `ant` profile is used.
        # No SDK retries: every attempt must pass through the spending ledger.
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, base_url=API_BASE_URL, max_retries=0, timeout=90.0, http_client=http_client
        )

    def __repr__(self) -> str:
        return f"AnthropicModel({self.model_id!r})"

    async def turn(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> Turn:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self._max_tokens,
            "system": system,
            "tools": tools,
            "messages": messages,
            "output_config": {"effort": self._effort},
            # One breakpoint, on the last block: a question's later calls reread its earlier ones.
            "cache_control": {"type": "ephemeral"},
        }
        if self.uses_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        try:
            response = await self._client.beta.messages.create(**kwargs)
        except (anthropic.APIConnectionError, anthropic.APIResponseValidationError) as e:
            # A timeout, a connection lost mid-response, or a 200 that failed to parse: the request
            # may have run and been billed. (APITimeoutError is an APIConnectionError.)
            raise ModelError(type(e).__name__, maybe_billed=True) from None
        except anthropic.APIError as e:
            status = getattr(e, "status_code", None)
            raise ModelError(f"{type(e).__name__}{f' {status}' if status else ''}") from None
        return Turn(
            content=list(response.content),
            texts=[b.text for b in response.content if b.type == "text"],
            tool_uses=[ToolUse(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"],
            stop_reason=response.stop_reason or "",
            usage=_usage_parts(response.usage, self.model_id),
        )


def _usage(u: Any) -> Usage:
    return Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


def _usage_parts(usage: Any, requested: str) -> list[tuple[Usage, str]]:
    """Top-level usage covers only the attempt that produced the message; with a fallback, each
    attempt (the declined one included) is an entry of usage.iterations, priced at its own model."""
    parts = [(_usage(i), getattr(i, "model", None) or requested) for i in getattr(usage, "iterations", None) or []
             if getattr(i, "type", "") in ("message", "fallback_message")]
    return parts or [(_usage(usage), requested)]


@dataclass
class FakeModel:
    """No AI: searches once with the question, then lists the posts found, cited by number.

    It exercises everything around the model (tools, sources, citations, limits, the page) at no
    cost, so the demo can run and be tested before anyone spends on a real key.
    """

    kind: str = "fake"
    model_id: str = "fake"
    uses_fallbacks: bool = False

    async def turn(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> Turn:
        chars = len(system) + len(json.dumps(tools)) + len(json.dumps(messages, default=str))
        usage = [(Usage(input_tokens=chars // 4, output_tokens=60), "fake")]
        question = messages[0]["content"]
        if len(messages) == 1:
            content = [{"type": "tool_use", "id": "fake_1", "name": "search_posts",
                        "input": {"query": str(question)[:300], "limit": 5}}]
            use = ToolUse("fake_1", "search_posts", content[0]["input"])
            return Turn(content, [], [use], "tool_use", usage)
        found: list[tuple[int, str]] = []
        for block in messages[-1]["content"]:
            try:
                data = json.loads(block.get("content", ""))
            except (TypeError, ValueError):
                continue
            for post in data.get("posts", []) if isinstance(data, dict) else []:
                if isinstance(post, dict) and isinstance(post.get("source"), int):
                    found.append((post["source"], str(post.get("title", ""))[:120]))
        if not found:
            text = "No retrieved post answers this question."
        else:
            lines = "\n".join(f"- {title} [{n}]" for n, title in found[:5])
            text = f"Demo mode, no AI: these Hive posts matched your question.\n{lines}"
        content = [{"type": "text", "text": text}]
        return Turn(content, [text], [], "end_turn", usage)
