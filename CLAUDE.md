# CLAUDE.md

Guidance for working on haf_ai_ui (Ask Hive), the demo front end for HAF AI.

## Project Overview

A visitor asks a question; Claude answers it using only the Hive posts, profiles, communities and
reports it retrieves through HAF AI's MCP tools, and the page links every cited one. HAF AI (github.com/hdev-core/haf_ai) stays
model-free; the model, its key and its spending live only here.

## Directory Structure

```
src/haf_ai_ui/
  __main__.py  entry point: builds the model (fake or Claude), runs uvicorn
  app.py       Starlette app: page, /api/config, POST /api/ask, origin/body/host checks, headers
  ask.py       one question: tool loop, system prompt, exposed tools, argument caps, outcomes
  model.py     AnthropicModel (official SDK, beta endpoint for fallbacks), FakeModel, key file
  hafai.py     MCP JSON-RPC client for HAF AI (Streamable HTTP, JSON or SSE answers)
  sources.py   tool results -> what the model sees (no URLs, numbered sources), server-built links
  text.py      model text -> page text (links removed, citations checked)
  spend.py     daily cap with per-call reservations, kept in a file
  limits.py    per-visitor limits, visitor identity (trusted X-Real-IP, IPv6 /64)
  pricing.py   list prices and the models that take server-side fallbacks
  config.py    Settings from HAF_AI_UI_* variables
  static/      index.html, app.js, connect.js, style.css, comb.svg (no inline script: the CSP forbids it)
tests/         pytest, offline; fixtures/ are HAF AI responses recorded from testapi
```

## Development Commands

```sh
python -m venv .venv
.venv/Scripts/pip install -c constraints.txt -e ".[dev]"     # .venv/bin on Linux
.venv/Scripts/python -m pytest -q
.venv/Scripts/ruff check src tests
.venv/Scripts/python -m mypy
```

On Windows the compiled mypy wheel can be blocked by Application Control:
`MYPY_USE_MYPYC=0 pip install --no-binary mypy mypy==2.4.0`.

## Rules that hold the design together

- **The model never sees a URL, and the page shows only server-built links.** `sources.py`
  strips `link`/`citation`/`url` fields and numbers posts, profiles, communities and reports; `text.py` removes any link the model
  writes and drops citations of unknown numbers. An answer with no valid citation is not shown.
  While Claude works, the page lists the sources found so far, never answer text. (The answer is
  not streamed: tried 2026-12-28, the API sent nothing until the reply was finished whenever the
  request held a tool result.)
- **A report reaches the model whole or not at all** (`SourceRegistry._report`): cutting its rows, as is
  done with lists of posts, would leave a total that does not match them. It is one source.
- **No front end is favoured.** Links use `HAF_AI_UI_FRONTEND_URL`; the system prompt forbids
  recommending or comparing apps. Never name a front end in the prompt, the tool descriptions
  (`ask.TOOL_DESCRIPTIONS`, written here on purpose) or the page, with one exception: the page's
  "Explore Hive" section lists front ends, explorers and other sites, each group in alphabetical
  order, with a neutral word on what each is for and no praise. The model never sees that list.
- **The key comes only from a file** (`load_api_key`), passed explicitly to the SDK so no
  environment variable or local `ant` profile is picked up. Never log it, return it, or put it
  in an exception message. The service refuses to start with any `ANTHROPIC_*` variable set.
- **Every model call reserves its cost bound first** (`Asker.call_bound`, one token per byte of
  input at the cache-write price plus max_tokens of output, plus a second attempt at the dearest
  price with fallbacks). The SDK runs with `max_retries=0` so no attempt escapes the ledger; a
  timeout or an unknown failure charges the bound. Fallback turns are priced per attempt from
  `usage.iterations`. Do not call the model outside `Asker.ask`.
- **Claude Opus 5.5 / Sonnet 5.5 reject forced `tool_choice` and disabled thinking**: send
  neither. Assistant content goes back unchanged (thinking blocks included).
- Real API spending, creating hosted instances or pushing need the maintainer's approval; tests
  use the fake or scripted model and the SDK with a mocked transport.
- Line endings are LF (`.gitattributes`). No AI attribution lines in commits.
