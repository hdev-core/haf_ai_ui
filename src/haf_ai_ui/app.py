"""The HTTP service: the page, its config, and POST /api/ask."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import ipaddress
import json
import logging
import re
import secrets
import socket
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .ask import Asker, Found, Outcome
from .config import LOCAL_HOSTS, Settings
from .limits import VisitorLimits, forwarded_address, visitor_address, visitor_key

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 4096
MIN_QUESTION = 3
MAX_QUESTION = 500
STATIC_DIR = str(files("haf_ai_ui") / "static")
CONNECT_PAGE = (files("haf_ai_ui") / "pages" / "connect.html").read_text(encoding="utf-8")

SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cross-origin-opener-policy": "same-origin",
}


class SecurityHeaders:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        static = scope.get("path", "").startswith("/static/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
                if static and not any(k.lower() == b"cache-control" for k, _ in headers):
                    # Revalidated on every load (StaticFiles sends ETags): a new release's script
                    # is used at once, not after a heuristic cache lifetime.
                    headers.append((b"cache-control", b"no-cache"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _error(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    headers = {}
    if retry_after is not None:
        body["error"]["retry_after_s"] = retry_after
        headers["Retry-After"] = str(retry_after)
    return JSONResponse(body, status_code=status, headers=headers)


_INTERNAL = "Something went wrong."


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _read_body(request: Request) -> bytes | None:
    """The body, or None if it is larger than MAX_BODY_BYTES (read no further than that)."""
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
        return None
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


_NUMERIC_HOST = re.compile(r"(?:0[xX][0-9a-fA-F]*|[0-9]+)(?:\.(?:0[xX][0-9a-fA-F]*|[0-9]+)){0,3}")


def _public(url: str) -> bool:
    """Whether visitors could reach `url`: https, and a host that is not a local or private
    address (in any spelling: "127.1", "2130706433", "[::ffff:127.0.0.1]", "localhost.") or a
    name without a dot (a container's service name). A convenience check, not a guarantee."""
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".")
    if parts.scheme != "https" or not host or host in LOCAL_HOSTS or host.endswith(".localhost"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            return False
        if not _NUMERIC_HOST.fullmatch(host):
            return True
        try:  # "127.1", "0x7f.1", "2130706433": what a resolver reads as an IPv4 address
            address = ipaddress.ip_address(socket.inet_aton(host))
        except OSError:
            return False
    return address.is_global  # False for loopback, private, link-local, unspecified, ::ffff:0:0/96


def _same_origin(request: Request) -> bool:
    """A browser sends Origin on every POST fetch; it must name the host the page came from."""
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if not origin or not host:
        return False
    parts = urlsplit(origin)
    return parts.scheme in ("http", "https") and parts.netloc.lower() == host.lower()


def _question(body: bytes) -> str | None:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):  # deeply nested JSON raises RecursionError
        return None
    question = data.get("question") if isinstance(data, dict) else None
    if not isinstance(question, str):
        return None
    question = " ".join("".join(c for c in question if c.isprintable() or c.isspace()).split())
    return question if MIN_QUESTION <= len(question) <= MAX_QUESTION else None


def create_app(settings: Settings, asker: Asker, *, limits: VisitorLimits | None = None,
               lifespan_resources: list[Any] | None = None) -> Starlette:
    limits = limits or VisitorLimits(settings.per_10min, settings.per_day)
    state = {"in_flight": 0, "warned_untrusted_ip": False}
    # Keys the visitor ids in the log: a plain hash of an address is reversed by trying them all.
    # New each start, so ids are comparable within one run only.
    log_key = secrets.token_bytes(16)
    # Streamed questions under way: asyncio itself keeps only a weak reference to a task.
    running: set[asyncio.Task[Any]] = set()

    def result(outcome: Outcome) -> dict[str, Any]:
        return {"status": outcome.status, "answer": outcome.answer, "sources": outcome.sources,
                "links_open_on": settings.frontend_name}

    async def index(request: Request) -> Response:
        return FileResponse(f"{STATIC_DIR}/index.html", headers={"cache-control": "no-cache"})

    # The address comes from settings (validated as a plain https URL) and is escaped anyway. A
    # local address (HAF AI reached on this host) is no use to visitors: the page is not served.
    connect_url = settings.connect_url or settings.haf_ai_url
    connect_page = CONNECT_PAGE.replace("{{MCP_URL}}", html.escape(connect_url)) if _public(connect_url) else None

    async def connect(request: Request) -> Response:
        if connect_page is None:
            return _error(404, "not_found", "Not found.")
        return HTMLResponse(connect_page, headers={"cache-control": "no-cache"})

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def version(request: Request) -> Response:
        return JSONResponse(settings.git_hash)

    def visitor(request: Request) -> tuple[str, float]:
        """Who is asking, and what is left of their share of today's budget."""
        client = request.client.host if request.client else None
        key = visitor_key(client, request.headers.getlist("x-real-ip"), settings.trusted_proxies)
        return key, settings.daily_cap_usd * settings.visitor_share - limits.spent_today(key)

    def questions_left(request: Request) -> int:
        key, allowance = visitor(request)
        return limits.left(key) if allowance > 0 else 0

    async def config(request: Request) -> Response:
        return JSONResponse({
            "frontend": {"name": settings.frontend_name, "url": settings.frontend_url},
            # The page's link check accepts these too (static/app.js safeLink).
            "resolver": settings.resolver_url or None,
            "reports": settings.reports_url,
            "model": {"kind": asker.model.kind, "id": asker.model.model_id},
            "limits": {"per_10min": settings.per_10min, "per_day": settings.per_day,
                       "question_chars": MAX_QUESTION},
            "budget_left": asker.can_start(),
            "questions_left": questions_left(request),
            "connect": connect_page is not None,
            "version": settings.git_hash,
        }, headers={"cache-control": "no-store"})

    async def ask(request: Request) -> Response:
        if not _same_origin(request):
            return _error(403, "forbidden_origin", "Questions are accepted only from this site's page.")
        if not request.headers.get("content-type", "").lower().startswith("application/json"):
            return _error(415, "unsupported_media_type", "Send JSON.")
        body = await _read_body(request)
        if body is None:
            return _error(413, "too_large", "The request is too large.")
        question = _question(body)
        if question is None:
            return _error(400, "bad_question", f"Ask a question of {MIN_QUESTION} to {MAX_QUESTION} characters.")
        if not asker.can_start():
            return _error(503, "budget", "The demo's daily budget is used up. It resets at 00:00 UTC.")
        if state["in_flight"] >= settings.max_concurrent:
            return _error(503, "busy", "The demo is busy. Please try again in a moment.", 10)
        client = request.client.host if request.client else None
        real_ips = request.headers.getlist("x-real-ip")
        key, allowance = visitor(request)
        if real_ips and key == visitor_key(client, [], settings.trusted_proxies) and not state["warned_untrusted_ip"]:
            # Most likely HAF_AI_UI_TRUSTED_PROXIES misses the proxy: then all visitors share one limit.
            state["warned_untrusted_ip"] = True
            log.warning("X-Real-IP ignored: peer %s is not in HAF_AI_UI_TRUSTED_PROXIES", client)
        if allowance <= 0:
            return _error(429, "per_day", "You have used your share of today's budget. It resets at 00:00 UTC.")
        refusal = limits.acquire(key)
        if refusal is not None:
            return _error(429, refusal.code, refusal.message, refusal.retry_after_s)
        state["in_flight"] += 1
        started = time.monotonic()

        async def run(on_found: Callable[[Found], None] | None = None) -> dict[str, Any] | None:
            """The result, or None after an unexpected error. Frees the visitor's place either way."""
            refund = False
            try:
                address = visitor_address(client, real_ips, settings.trusted_proxies)
                forwarded = forwarded_address(address) if settings.forward_visitor_ip and address is not None else None
                outcome = await asker.ask(question, max_spend=allowance, visitor=forwarded, on_found=on_found,
                                          on_spend=lambda cost: limits.charge(key, cost))
                refund = outcome.status in ("unavailable", "budget") and outcome.cost_usd == 0
            except Exception:
                log.exception("question failed")
                return None
            finally:
                state["in_flight"] -= 1
                limits.release(key, refund)
            # No address and no question text in the log: a short keyed hash tells visitors apart.
            visitor_id = hmac.new(log_key, key.encode(), hashlib.sha256).hexdigest()[:10]
            log.info("ask visitor=%s status=%s tools=%d cost=%.5f secs=%.1f", visitor_id, outcome.status,
                     outcome.tool_calls, outcome.cost_usd, time.monotonic() - started)
            return {**result(outcome), "questions_left": questions_left(request)}

        if "text/event-stream" not in request.headers.get("accept", "").lower():
            answered = await run()
            if answered is None:
                return _error(500, "internal", _INTERNAL)
            return JSONResponse(answered, headers={"cache-control": "no-store"})

        progress: asyncio.Queue[Found | None] = asyncio.Queue()
        # A task of its own: a visitor who leaves does not cancel it, so the question is charged
        # what it cost, and the visitor's place is freed even if nobody reads the stream.
        task = asyncio.create_task(run(progress.put_nowait))
        running.add(task)
        task.add_done_callback(running.discard)
        task.add_done_callback(lambda _: progress.put_nowait(None))

        async def events() -> AsyncIterator[str]:
            while (found := await progress.get()) is not None:
                yield _event({"found": found})
            yield _event(task.result() or {"error": {"code": "internal", "message": _INTERNAL}})

        # no-transform and x-accel-buffering: a proxy must not hold the events back.
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"cache-control": "no-store, no-transform", "x-accel-buffering": "no"})

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for resource in lifespan_resources or []:
                await resource.aclose()

    middleware = [Middleware(SecurityHeaders)]
    if settings.allowed_hosts:
        # Loopback names stay allowed for the container's own healthcheck.
        hosts = [*settings.allowed_hosts, "localhost", "127.0.0.1", "[::1]"]
        middleware.append(Middleware(TrustedHostMiddleware, allowed_hosts=hosts))
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/connect", connect),
            # Served at both: slash redirects are off (below).
            Route("/connect/", connect),
            Route("/health", health),
            Route("/version", version),
            Route("/api/config", config),
            Route("/api/ask", ask, methods=["POST"]),
            Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        ],
        middleware=middleware,
        lifespan=lifespan,
    )
    # Starlette's slash redirect names the scheme it sees: http, behind the TLS proxy. A path
    # with or without a stray slash is a 404 instead.
    app.router.redirect_slashes = False
    return app
