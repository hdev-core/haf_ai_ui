"""Settings from the environment."""

from __future__ import annotations

import pytest

from haf_ai_ui.config import ConfigError, Settings


def test_defaults_are_the_safe_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings.from_env()
    assert s.model == "fake" and s.frontend_url == "https://hive.blog" and s.frontend_name == "hive.blog"
    assert s.model_id == "claude-sonnet-5-5" and s.effort == "medium"
    assert s.daily_cap_usd == 3.0 and (s.per_10min, s.per_day) == (5, 20)
    assert s.trusted_proxies == () and s.allowed_hosts == () and s.resolver_url == ""


def test_the_resolver_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAF_AI_UI_RESOLVER_URL", "https://node.example/haf-ai-api/")
    assert Settings.from_env().resolver_url == "https://node.example/haf-ai-api"
    monkeypatch.setenv("HAF_AI_UI_RESOLVER_URL", "off")
    assert Settings.from_env().resolver_url == ""


def test_values_and_empty_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAF_AI_UI_FRONTEND_URL", "https://front.example/")
    monkeypatch.setenv("HAF_AI_UI_MODEL", "anthropic")
    monkeypatch.setenv("HAF_AI_UI_MODEL_ID", "claude-haiku-5-5")
    monkeypatch.setenv("HAF_AI_UI_DAILY_CAP_USD", "1.5")
    monkeypatch.setenv("HAF_AI_UI_TRUSTED_PROXIES", "172.16.0.0/12, fd00::1")
    monkeypatch.setenv("HAF_AI_UI_ALLOWED_HOSTS", "Ask.Example,localhost")
    monkeypatch.setenv("HAF_AI_UI_PER_DAY", "")
    s = Settings.from_env()
    assert s.frontend_url == "https://front.example" and s.frontend_name == "front.example"
    assert s.model == "anthropic" and s.model_id == "claude-haiku-5-5" and s.daily_cap_usd == 1.5
    assert [str(n) for n in s.trusted_proxies] == ["172.16.0.0/12", "fd00::1/128"]
    assert s.allowed_hosts == ("ask.example", "localhost") and s.per_day == 20


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FRONTEND_URL", "http://front.example"),
        ("FRONTEND_URL", "https://front.example/path"),
        ("FRONTEND_URL", "https://front.example/?q=1"),
        ("FRONTEND_URL", "https://user:pw@front.example"),
        ("FRONTEND_URL", "javascript:alert(1)"),
        ("HAF_AI_URL", "ftp://node.example/mcp"),
        ("MODEL", "gpt"),
        ("EFFORT", "extreme"),
        ("DAILY_CAP_USD", "-1"),
        ("DAILY_CAP_USD", "lots"),
        ("PER_10MIN", "0"),
        ("TRUSTED_PROXIES", "everyone"),
        ("RESOLVER_URL", "http://node.example/haf-ai-api"),
        ("RESOLVER_URL", "https://node.example/haf-ai-api?x=1"),
        ("RESOLVER_URL", "https://node.example/haf ai"),
        ("RESOLVER_URL", "javascript:alert(1)"),
    ],
)
def test_bad_values_are_refused(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(f"HAF_AI_UI_{name}", value)
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_local_http_is_allowed_for_development(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAF_AI_UI_HAF_AI_URL", "http://localhost:8000/mcp")
    assert Settings.from_env().haf_ai_url == "http://localhost:8000/mcp"


def test_forward_visitor_ip_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAF_AI_UI_FORWARD_VISITOR_IP", raising=False)
    assert Settings.from_env().forward_visitor_ip is False
    monkeypatch.setenv("HAF_AI_UI_FORWARD_VISITOR_IP", "TRUE")
    assert Settings.from_env().forward_visitor_ip is True
    monkeypatch.setenv("HAF_AI_UI_FORWARD_VISITOR_IP", "yes")
    with pytest.raises(ConfigError):
        Settings.from_env()
