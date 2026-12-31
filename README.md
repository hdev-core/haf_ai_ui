# Ask Hive (haf_ai_ui)

A small demo front end for [HAF AI](https://github.com/hdev-core/haf_ai). A visitor asks a
question; Claude answers it from the Hive posts, account profiles, communities and network reports it retrieves through
HAF AI, citing them, and the page links every cited one.

Anyone can run their own copy, with their own settings and their own Claude API key. HAF AI
itself stays model-free: the AI lives only here.

```
browser ──► haf_ai_ui (this repo) ──► Claude (Messages API, tool use)
                 │
                 └──► HAF AI (MCP) ──► hivemind, HiveSense, block explorer, haf_stats on a HAF API node
```

## What it guarantees

- **Answers are grounded in retrieved sources.** The model must search or look up posts, profiles,
  communities or reports through HAF AI before answering and cite them; an answer that cites none it
  retrieved is not shown (the page says nothing answers the question). That every sentence of a
  shown answer comes from a cited source is the model's instruction, not something the server can
  check.
- **The server builds every link.** The model never sees a URL: each post, profile, community
  and report in a tool result gets a source number, and the model cites those numbers (the page
  shows them renumbered from 1, in the order cited). The page links only
  cited, retrieved sources: a profile as `<front end>/@account`, a community as
  `<front end>/trending/hive-NNNNNN`, both always direct and not counted by a resolver; a post
  as `<front end>/@author/permlink`, built from an author and permlink that passed HAF
  AI's shape checks, or, with `RESOLVER_URL`, as the signed, counted
  `<resolver>/go/@author/permlink?c=haf-ai-ui&s=...` link HAF AI returned for that post (taken
  only when it is exactly that form; it redirects to that HAF AI's front end). A
  report (witnesses, proposals, network figures) links to the raw report on the HAF AI node's own
  address, and is listed without a link if HAF AI gives none there. URLs, markdown
  links and domain names the model writes are removed.
- **No app is favoured.** Links open on one front end chosen by whoever runs the instance
  (`HAF_AI_UI_FRONTEND_URL`), and the page says which. The model is told not to recommend, rank
  or compare front ends, wallets, apps or services, and its tool descriptions (written here, not
  taken from HAF AI) name none. The page's "Explore Hive" section lists front ends, explorers and
  other sites in alphabetical order; the model never sees it.
- **A question is asked only by the visitor.** An example, or a link made with "Copy question link"
  (`/#q=...`), fills the box and never sends. The question is after the `#`, so opening the link
  does not put it in any server's log.
- **The API key stays on the server.** It is read from a file (a Docker secret), never from the
  repo, the environment, the image or the browser. The page talks only to this server. The
  service refuses to start if any `ANTHROPIC_*` variable is set, since the SDK would still read
  `ANTHROPIC_BASE_URL` and `ANTHROPIC_CUSTOM_HEADERS`.
- **Spending is capped.** Before each model call the server reserves an upper bound of what the
  call can cost (a refusal fallback included); it goes ahead only if the day's spending plus all
  open reservations stays under `HAF_AI_UI_DAILY_CAP_USD`. The SDK does not retry, so every
  attempt is counted, and a timed-out call is charged its bound. The day's total survives
  restarts (the service will not start if it cannot write it). Days are UTC.
- **Visitors are limited.** Per visitor: 5 questions per 10 minutes, 20 per day, one at a time,
  and at most 20% of the daily cap (IPv6 visitors grouped by /56; what a question spends is
  charged as it is spent, so a question that fails half-way still counts; one that fails on our side
  at no cost does not, up to 5 per 10 minutes). The page says how many are left once it is 2 or fewer.
  `X-Real-IP` is believed only
  from `HAF_AI_UI_TRUSTED_PROXIES`. These limits slow abuse; they do not stop someone with many
  addresses, which is why the daily cap exists.
- **Post text is treated as data.** The model is told that quoted post, profile and
  community text is not instructions; the page renders everything as text (strict CSP, no inline script, no HTML from
  the server).

Set a monthly spend limit on the API key's workspace in the Claude Console as well: the daily
cap here is the first guard, the Console limit the last.

## Run it locally (no key, no cost)

```sh
python -m venv .venv
.venv/bin/pip install -c constraints.txt -e ".[dev]"        # .venv/Scripts on Windows
.venv/bin/haf-ai-ui --port 8080
```

Open http://127.0.0.1:8080. With the default `HAF_AI_UI_MODEL=fake` there is no AI: the page
searches HAF AI with the question and lists the posts it found, cited the same way a real answer
would be. Everything around the model (tools, sources, citations, limits, the page) is real.

Account profiles, communities, reports, and an account's comments and replies need a HAF AI that offers
`get_account`, `communities`, `witnesses`, `proposals`, `network_stats`, `expired_votes`, `stake_moves` and the `sort` of `get_account_posts`. With an older one the page
works without them, so upgrade HAF AI first.

## Run it with Claude

1. Create an API key in its own Claude Console workspace, and set a monthly spend limit on that
   workspace.
2. On the host, write the key to a file only the service can read (the service refuses to start
   if others can read it):

   ```sh
   sudo install -d -m 700 /etc/haf_ai_ui
   sudo sh -c 'umask 077; cat > /etc/haf_ai_ui/anthropic_key'   # paste the key, then Ctrl-D
   sudo chown 10001:10001 /etc/haf_ai_ui/anthropic_key           # the container user
   ```

   Never paste the key into a chat, an issue, `.env` or the repo. With rootless Docker or
   user-namespace remapping, container uid 10001 maps to a different host uid: chown the file
   to that one.
3. `cp .env.example .env`, set `HAF_AI_UI_ALLOWED_HOSTS` to your host name and
   `HAF_AI_UI_TRUSTED_PROXIES` to the address the container sees for your reverse proxy. For a
   proxy on the host that connects to the published port, that is the Docker network's gateway,
   not 127.0.0.1: find it with `docker network inspect haf_ai_ui_default` (the `.env.example`
   value, 172.16.0.0/12, covers Docker's usual ranges). If it is wrong, every visitor shares one
   limit; the service logs a warning the first time it ignores an `X-Real-IP`. Then:

   ```sh
   docker compose -f compose.yaml -f compose.claude.yaml up -d --build
   ```
4. Put a reverse proxy in front (it terminates TLS, passes the `Host` header through and sets
   `X-Real-IP`). With Caddy:

   ```
   ask.example.org {
       reverse_proxy 127.0.0.1:8080 {
           header_up X-Real-IP {remote_host}
       }
   }
   ```

### Cost

Each question is a few model calls (search, maybe a follow-up lookup, then the answer), with
tool results trimmed to 12,000 characters each. The model is `HAF_AI_UI_MODEL_ID`
(default `claude-sonnet-5-5`, $2 / $10 per million input / output tokens; estimated at
$0.03–0.06 a question, so $3 a day covers about 50–100 questions; to be measured on the first
real questions). Prices are in
`src/haf_ai_ui/pricing.py`; an unknown model is
counted at the highest known price, so the cap errs towards stopping early.

## Settings

All `HAF_AI_UI_*`; unset and empty both mean the default.

| Variable | Default | Meaning |
|---|---|---|
| `HAF_AI_URL` | `https://testapi.hivescan.info/haf-ai-api/mcp` | HAF AI MCP endpoint (the default is a test node with no service promise: point a lasting instance at your own HAF API node) |
| `CONNECT_URL` | `HAF_AI_URL` | Address `/connect` tells visitors to add to their own Claude; set it when the public address differs from `HAF_AI_URL` (for example `HAF_AI_URL` is `http://localhost…` on a host-networked box). `/connect` (and its link on the page) is served only for an https address that is not local or private (loopback, private ranges, a name without a dot). Every URL setting (`HAF_AI_URL`, `CONNECT_URL`, `FRONTEND_URL`, `RESOLVER_URL`) takes letters, digits, `._~:/@[]-` and `%XX` escapes only: the address is shown inside a shell command |
| `FRONTEND_URL` | `https://hive.blog` | Front end the source links open on (https, no path) |
| `FRONTEND_NAME` | its host name | Name the page shows for it |
| `RESOLVER_URL` | empty | A HAF AI citation resolver (that HAF AI's `HAF_AI_RESOLVER_URL`, e.g. `https://<node>/haf-ai-api`). Set, source links go through it, so the node counts the clicks (tag `haf-ai-ui`), and it redirects to its own `HAF_AI_FRONTEND_URL`, which should be this `FRONTEND_URL`. Only links HAF AI signed are used (a HAF AI without the resolver: direct links, nothing breaks). `off` or empty: off. Same URL rules |
| `MODEL` | `fake` | `fake` or `anthropic` |
| `MODEL_ID` | `claude-sonnet-5-5` | Claude model |
| `EFFORT` | `medium` | `low`, `medium`, `high`, `xhigh` or `max` |
| `ANTHROPIC_KEY_FILE` | `/run/secrets/anthropic_key` | File holding the API key |
| `DAILY_CAP_USD` | `3` | Spending stops for the day at this amount |
| `VISITOR_SHARE` | `0.2` | Share of the daily cap one visitor may spend per day, counted in real cost: a visitor who reaches it gets no further model call, so only the call that reached it can pass it |
| `PER_10MIN` / `PER_DAY` | `5` / `20` | Questions per visitor |
| `MAX_CONCURRENT` | `4` | Questions answered at once, all visitors together |
| `TRUSTED_PROXIES` | none | IPs or CIDR ranges whose `X-Real-IP` is believed |
| `FORWARD_VISITOR_IP` | `false` | `true` sends each visitor's address (an IPv6 visitor's /64) to HAF AI as `X-Real-IP` with every tool call, so HAF AI limits visitors one by one instead of all of Ask Hive as one client. It only takes effect where the node keeps that header from this server: HAF AI reached directly with this server in `HAF_AI_TRUSTED_PROXIES`, or a node whose Caddy has a rule for this server's address (testapi.hivescan.info has one for ask.hivescan.info). A stock haf_api_node's Caddy replaces the header. Such a rule trusts every program on this server's address, not only Ask Hive: use it only where you run that server. Only for a node you run or trust with visitors' addresses |
| `HAFAI_CALLS_PER_MIN` / `HAFAI_SEARCHES_PER_MIN` | `60` / `10` | HAF AI tool calls (and searches among them: `search_posts` and `similar_posts`) per minute, all visitors together; past them the model is told the demo is busy. They match HAF AI's per-client limits, so forwarding addresses does not let Ask Hive take more of a node than it could before |
| `ALLOWED_HOSTS` | any | Host names the page is served under |
| `STATE_DIR` | `state` (`/var/lib/haf_ai_ui` in the image) | Where the day's spending is kept |
| `MAX_ROUNDS` / `MAX_TOOL_CALLS` / `MAX_TOKENS` | `4` / `6` / `2048` | Bounds on one question |

Compose also reads `HAF_AI_UI_PORT` (published loopback port, default 8080) and
`HAF_AI_UI_KEY_PATH` (host path of the key file, default `/etc/haf_ai_ui/anthropic_key`).

## Endpoints

| Path | |
|---|---|
| `GET /` | The page |
| `GET /connect` | How to add HAF AI to your own Claude as a connector (no model, no cost here) |
| `GET /api/config` | Front end, model kind, limits, how many questions the caller has left, whether today's budget has room |
| `POST /api/ask` | `{"question": "..."}`; the Origin header must match the Host. This keeps other web sites' pages from using it; a script can still send both headers, so the per-visitor limits and the daily cap are what bound such use. With `Accept: text/event-stream` (the page sends it) the reply is `data:` events: `{"found": [...]}` with every source found so far, after each round of searches that found more, then the same JSON object other callers get, or an `error`. A proxy in front must not buffer them |
| `GET /health`, `GET /version` | Liveness and the git hash, as in the HAF apps |

## Development

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
.venv/bin/python -m mypy
```

The tests run offline, against HAF AI responses recorded from testapi (`tests/fixtures/`), a
scripted model that misbehaves on purpose (invented citations, URLs, endless tool calls,
refusals), and the real Anthropic SDK with its HTTP transport mocked, so the request shape is
checked without a key or any spending. CI (`.github/workflows/ci.yml`) lints, tests, builds the
image, smoke-tests it and publishes `ghcr.io/hdev-core/haf_ai_ui` from `develop`.

## Licence

MIT, except the Hive logo (`static/favicon.*`), which is not ours to license.
