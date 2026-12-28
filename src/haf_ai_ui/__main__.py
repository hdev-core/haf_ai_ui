"""haf-ai-ui [--host H] [--port P]: serve the demo page and its API."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import httpx
import uvicorn

from .app import create_app
from .ask import Asker
from .config import ConfigError, Settings
from .hafai import HafAiClient
from .limits import CallBudget
from .model import AnthropicModel, FakeModel, KeyFileError, ModelClient, check_environment, load_api_key
from .spend import SpendLedger


def build(settings: Settings) -> tuple[Asker, httpx.AsyncClient]:
    model: ModelClient
    if settings.model == "anthropic":
        check_environment()
        model = AnthropicModel(load_api_key(settings.key_file), settings.model_id, settings.effort,
                               settings.max_tokens)
    else:
        model = FakeModel()
    http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0), follow_redirects=False)
    ledger = SpendLedger(settings.daily_cap_usd, Path(settings.state_dir) / "spend.json")
    try:
        ledger.check_writable()
    except OSError as e:
        raise ConfigError(f"state directory {settings.state_dir} is not writable ({e.strerror})") from None
    asker = Asker(model, HafAiClient(settings.haf_ai_url, http), ledger, settings.frontend_url,
                  max_rounds=settings.max_rounds, max_tool_calls=settings.max_tool_calls,
                  max_tokens=settings.max_tokens,
                  call_budget=CallBudget(settings.hafai_calls_per_min, settings.hafai_searches_per_min),
                  resolver_url=settings.resolver_url, reports_url=settings.reports_url)
    return asker, http


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="haf-ai-ui", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = Settings.from_env()
        asker, http = build(settings)
    except (ConfigError, KeyFileError) as e:
        print(f"haf-ai-ui: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    logging.getLogger(__name__).info(
        "model=%s/%s links open on %s, daily cap $%.2f", asker.model.kind, asker.model.model_id,
        settings.frontend_url, settings.daily_cap_usd)
    app = create_app(settings, asker, lifespan_resources=[http])
    # No access log: it would record visitors' addresses. proxy_headers off: limits.visitor_key
    # decides which proxy to believe.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False,
                server_header=False)


if __name__ == "__main__":
    main()
