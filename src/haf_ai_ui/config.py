"""Settings from HAF_AI_UI_* environment variables. Unset and empty both mean the default."""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

PREFIX = "HAF_AI_UI_"

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# URL characters only, and a percent sign only as an escape: the connect page shows the address
# inside a shell command, where quotes, `&`, `;`, `$`, `%VAR%` or an invisible character would
# change what runs or what is copied.
_URL_CHARS = re.compile(r"(?:[A-Za-z0-9._~:/@\[\]-]|%[0-9A-Fa-f]{2})+")


class ConfigError(ValueError):
    """A setting has a value the service cannot run with."""


def _env(name: str, default: str) -> str:
    value = os.environ.get(PREFIX + name, "").strip()
    return value or default


def _int(name: str, default: int, lo: int, hi: int) -> int:
    raw = _env(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{PREFIX}{name} must be a whole number") from None
    if not lo <= value <= hi:
        raise ConfigError(f"{PREFIX}{name} must be between {lo} and {hi}")
    return value


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw not in ("true", "false"):
        raise ConfigError(f"{PREFIX}{name} must be true or false")
    return raw == "true"


def _float(name: str, default: float, lo: float, hi: float) -> float:
    raw = _env(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{PREFIX}{name} must be a number") from None
    if not lo <= value <= hi:
        raise ConfigError(f"{PREFIX}{name} must be between {lo} and {hi}")
    return value


def _base_url(name: str, default: str, *, allow_path: bool) -> str:
    """An https URL with no query or fragment (http only for localhost), without a trailing slash."""
    value = _env(name, default).rstrip("/")
    if not _URL_CHARS.fullmatch(value):
        raise ConfigError(
            f"{PREFIX}{name} must be a URL of letters, digits and ._~:/@[]- only (and %XX escapes)"
        )
    parts = urlsplit(value)
    local = parts.hostname in LOCAL_HOSTS
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ConfigError(f"{PREFIX}{name} must be an https URL")
    if not parts.hostname or parts.query or parts.fragment or parts.username or parts.password:
        raise ConfigError(f"{PREFIX}{name} must be a plain URL: no query, fragment or credentials")
    if parts.path and not allow_path:
        raise ConfigError(f"{PREFIX}{name} must not have a path")
    return value


def _networks(name: str) -> tuple[IPNetwork, ...]:
    raw = _env(name, "")
    try:
        return tuple(ipaddress.ip_network(item.strip(), strict=False) for item in raw.split(",") if item.strip())
    except ValueError:
        raise ConfigError(f"{PREFIX}{name} must be a comma-separated list of IP addresses or CIDR ranges") from None


@dataclass(frozen=True)
class Settings:
    # Where answers come from: a HAF AI MCP endpoint.
    haf_ai_url: str = "https://testapi.hivescan.info/haf-ai-api/mcp"
    # The HAF AI address the /connect page tells visitors to add to their own Claude. Empty means
    # haf_ai_url; set it when this service reaches HAF AI on an address visitors cannot use.
    connect_url: str = ""
    # The front end every source link opens on, and the name the page shows for it.
    frontend_url: str = "https://hive.blog"
    frontend_name: str = "hive.blog"
    # A HAF AI citation resolver (that HAF AI's HAF_AI_RESOLVER_URL, e.g.
    # https://<node>/haf-ai-api): source links go through it, so its node counts the clicks,
    # and it redirects to its own front end, which should be frontend_url. Empty or "off": direct
    # links. Only links HAF AI signed for this page go through it (sources.py).
    resolver_url: str = ""
    # "fake" (no AI, no key, no cost) or "anthropic".
    model: str = "fake"
    model_id: str = "claude-sonnet-5-5"
    effort: str = "medium"
    key_file: str = "/run/secrets/anthropic_key"
    # Spending and visitor limits.
    daily_cap_usd: float = 3.0
    # One visitor may spend at most this share of the daily cap per day, so no one drains it.
    visitor_share: float = 0.2
    per_10min: int = 5
    per_day: int = 20
    max_concurrent: int = 4
    # Where the day's spending is kept, so a restart does not reset the cap.
    state_dir: str = "state"
    # Proxies whose X-Real-IP header is believed; anyone else is identified by the connecting address.
    trusted_proxies: tuple[IPNetwork, ...] = ()
    # Send each visitor's address to HAF AI (as X-Real-IP), so a node that trusts this server
    # limits visitors one by one instead of as one client. Off: the address stays here.
    forward_visitor_ip: bool = False
    # HAF AI tool calls (and of them searches) per minute, all visitors together.
    hafai_calls_per_min: int = 60
    hafai_searches_per_min: int = 10
    # Host header allow-list; empty means any host (local development only).
    allowed_hosts: tuple[str, ...] = ()
    # Bounds on one question.
    max_rounds: int = 4
    max_tool_calls: int = 6
    max_tokens: int = 2048
    git_hash: str = "unspecified"

    @property
    def reports_url(self) -> str:
        """The HAF AI node's public address: links to its raw reports start with it."""
        parts = urlsplit(self.connect_url or self.haf_ai_url)
        return f"{parts.scheme}://{parts.netloc}"

    @classmethod
    def from_env(cls) -> Settings:
        frontend_url = _base_url("FRONTEND_URL", cls.frontend_url, allow_path=False)
        model = _env("MODEL", cls.model)
        if model not in ("fake", "anthropic"):
            raise ConfigError(f"{PREFIX}MODEL must be 'fake' or 'anthropic'")
        effort = _env("EFFORT", cls.effort)
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ConfigError(f"{PREFIX}EFFORT must be low, medium, high, xhigh or max")
        hosts = tuple(h.strip().lower() for h in _env("ALLOWED_HOSTS", "").split(",") if h.strip())
        haf_ai_url = _base_url("HAF_AI_URL", cls.haf_ai_url, allow_path=True)
        return cls(
            haf_ai_url=haf_ai_url,
            connect_url=_base_url("CONNECT_URL", haf_ai_url, allow_path=True),
            frontend_url=frontend_url,
            frontend_name=_env("FRONTEND_NAME", urlsplit(frontend_url).hostname or frontend_url),
            resolver_url=(
                _base_url("RESOLVER_URL", "", allow_path=True)
                if _env("RESOLVER_URL", "").lower() not in ("", "off")
                else ""
            ),
            model=model,
            model_id=_env("MODEL_ID", cls.model_id),
            effort=effort,
            key_file=_env("ANTHROPIC_KEY_FILE", cls.key_file),
            daily_cap_usd=_float("DAILY_CAP_USD", cls.daily_cap_usd, 0.0, 1000.0),
            visitor_share=_float("VISITOR_SHARE", cls.visitor_share, 0.01, 1.0),
            per_10min=_int("PER_10MIN", cls.per_10min, 1, 1000),
            per_day=_int("PER_DAY", cls.per_day, 1, 10000),
            max_concurrent=_int("MAX_CONCURRENT", cls.max_concurrent, 1, 64),
            state_dir=_env("STATE_DIR", cls.state_dir),
            trusted_proxies=_networks("TRUSTED_PROXIES"),
            forward_visitor_ip=_bool("FORWARD_VISITOR_IP", cls.forward_visitor_ip),
            hafai_calls_per_min=_int("HAFAI_CALLS_PER_MIN", cls.hafai_calls_per_min, 1, 600),
            hafai_searches_per_min=_int("HAFAI_SEARCHES_PER_MIN", cls.hafai_searches_per_min, 1, 120),
            allowed_hosts=hosts,
            max_rounds=_int("MAX_ROUNDS", cls.max_rounds, 2, 8),
            max_tool_calls=_int("MAX_TOOL_CALLS", cls.max_tool_calls, 1, 12),
            max_tokens=_int("MAX_TOKENS", cls.max_tokens, 256, 8192),
            git_hash=_env("GIT_HASH", cls.git_hash),
        )
