"""The HTTP service: origin, body, limits, headers, config."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import FakeHafAi, ScriptedModel, make_asker, text_turn, tool_turn
from starlette.testclient import TestClient

from haf_ai_ui.app import MAX_BODY_BYTES, create_app
from haf_ai_ui.ask import Asker
from haf_ai_ui.config import Settings
from haf_ai_ui.limits import VisitorLimits
from haf_ai_ui.model import FakeModel, ModelError
from haf_ai_ui.sources import SourceRegistry

STATIC = Path(__file__).resolve().parent.parent / "src" / "haf_ai_ui" / "static"

HOST = "testserver"
ORIGIN = {"Origin": f"http://{HOST}"}
PEER = "203.0.113.9"
SEARCH = ("search_posts", {"query": "resource credits", "limit": 4})


def client(model: Any = None, *, settings: Settings | None = None, cap: float = 3.0,
           hafai: FakeHafAi | None = None, **kw: Any) -> TestClient:
    settings = settings or Settings(git_hash="abc12345")
    asker = make_asker(model or FakeModel(), hafai or FakeHafAi(), cap=cap)
    return TestClient(create_app(settings, asker, **kw), client=(PEER, 50000))


def ask(c: TestClient, question: str = "how do resource credits work", headers: dict[str, str] | None = None) -> Any:
    return c.post("/api/ask", json={"question": question}, headers=headers if headers is not None else ORIGIN)


def test_ask_returns_answer_and_server_built_links() -> None:
    r = ask(client())
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["links_open_on"] == "hive.blog"
    assert all(s["link"].startswith("https://hive.blog/@") for s in body["sources"])
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "headers", [{}, {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": f"ftp://{HOST}"}]
)
def test_cross_origin_or_missing_origin_is_refused(headers: dict[str, str]) -> None:
    r = ask(client(), headers=headers)
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden_origin"


def test_content_type_body_size_and_question_shape() -> None:
    c = client()
    plain = {**ORIGIN, "content-type": "text/plain"}
    assert c.post("/api/ask", content=b"question=x", headers=plain).status_code == 415
    big = b'{"question": "' + b"a" * MAX_BODY_BYTES + b'"}'
    r = c.post("/api/ask", content=big, headers={**ORIGIN, "content-type": "application/json"})
    assert r.status_code == 413
    for bad in ("", "hi", "x" * 501, "​​​"):
        assert ask(c, bad).status_code == 400
    assert c.post("/api/ask", json=["q"], headers=ORIGIN).status_code == 400
    assert c.post("/api/ask", content=b"{", headers={**ORIGIN, "content-type": "application/json"}).status_code == 400


def test_visitor_limits_apply_per_address() -> None:
    limits = VisitorLimits(per_window=2, per_day=20)
    c = client(limits=limits)
    assert ask(c).status_code == 200
    assert ask(c).status_code == 200
    r = ask(c)
    assert r.status_code == 429 and r.json()["error"]["code"] == "per_10min"
    assert int(r.headers["retry-after"]) > 0


def test_spoofed_x_real_ip_from_an_untrusted_peer_does_not_buy_questions() -> None:
    c = client(limits=VisitorLimits(per_window=1, per_day=20))
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.1"}).status_code == 200
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.2"}).status_code == 429


def test_x_real_ip_from_a_trusted_proxy_separates_visitors() -> None:
    settings = Settings(trusted_proxies=(ipaddress.ip_network("0.0.0.0/0"), ipaddress.ip_network("::/0")))
    c = client(settings=settings, limits=VisitorLimits(per_window=1, per_day=20))
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.1"}).status_code == 200
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.2"}).status_code == 200
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.1"}).status_code == 429


def test_budget_used_up_refuses_before_counting_the_visitor() -> None:
    limits = VisitorLimits(per_window=1, per_day=1)
    c = client(ScriptedModel([], model_id="claude-opus-5-5"), cap=0.0, limits=limits)
    r = ask(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "budget"
    assert limits.acquire(PEER) is None  # the refused question was not counted
    assert c.get("/api/config").json()["budget_left"] is False


def test_unexpected_error_is_500_and_releases_the_visitor() -> None:
    def boom(messages: object) -> object:
        raise RuntimeError("bug")

    limits = VisitorLimits(per_window=5, per_day=20)
    c = client(ScriptedModel([boom, tool_turn(("search_posts", {"query": "x"})), text_turn("A [1].")]),
               limits=limits)
    assert ask(c).status_code == 500
    assert ask(c).status_code == 200  # not stuck in one_at_a_time


def test_config_shows_the_front_end_and_never_the_key() -> None:
    settings = Settings(frontend_url="https://front.example", frontend_name="Front", key_file="/run/secrets/k")
    body = client(settings=settings).get("/api/config").json()
    assert body["frontend"] == {"name": "Front", "url": "https://front.example"}
    assert body["model"] == {"kind": "fake", "id": "fake"}
    assert "key" not in str(body).lower()


def test_build_hands_the_resolver_to_the_asker(tmp_path) -> None:
    from haf_ai_ui.__main__ import build

    asker, _http = build(Settings(resolver_url="https://node.example/haf-ai-api", state_dir=str(tmp_path)))
    assert asker.resolver_url == "https://node.example/haf-ai-api"
    assert asker.reports_url == "https://testapi.hivescan.info"  # the default HAF AI's node


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_accepts_resolver_links_only_when_configured() -> None:
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    safe_link = re.search(r"function safeLink\(href\) \{.*?\n\}", script, re.S)
    assert safe_link
    probe = safe_link.group(0) + """
const out = [];
for (const resolver of [null, "https://node.example/haf-ai-api/"]) {
  config = {frontend: {url: "https://hive.blog"}, resolver};
  out.push([safeLink("https://hive.blog/@a/p"), safeLink("https://node.example/haf-ai-api/go/@a/p?c=haf-ai-ui&s=x"),
            safeLink("https://evil.example/go/@a/p"), safeLink("https://hive.blog/trending/hive-139531"),
            safeLink("https://hive.blog/login"), safeLink("https://evil.example/trending/hive-139531"),
            ...["/trending/photography", "/trending/hive-1/../../login", "/trending/hive-1?x=1",
                "/trending/x/trending/hive-1"].map((path) => safeLink("https://hive.blog" + path))]);
}
console.log(JSON.stringify(out));
"""
    done = subprocess.run(["node", "-e", "let config;" + probe], capture_output=True, text=True, check=True)
    community = "https://hive.blog/trending/hive-139531"
    assert json.loads(done.stdout) == [
        ["https://hive.blog/@a/p", None, None, community, None, None, *[None] * 4],
        ["https://hive.blog/@a/p", "https://node.example/haf-ai-api/go/@a/p?c=haf-ai-ui&s=x", None, community,
         None, None, *[None] * 4],
    ]


REPORTS = "https://node.example"
REPORT_LINKS = [
    "/hafbe-api/witnesses/gtg", "/hafbe-api/witnesses/a.b-c1", "/hafbe-api/proposals?status=active&page-size=20",
    "/haf-stats-api/network/vote-stats?from_date=2026-12-01&to_date=2026-12-28&granularity=day",
    "/hafbe-api/hbd/status?from-block=2026-12-26+00%3A00%3A00", "/hafah-api/blocks/112992274/operations",
]
NOT_REPORT_LINKS = [
    "/hafbe-api", "/hafbe-api/", "/balance-api/accounts", "/hafbe-api/../admin",
    "/hafbe-api/x/../../admin", "//evil.example",
    "/hafbe-api/%2e%2e/admin", "/hafbe-api/x?a=<b>", "/hafbe-api/x#y", "/hafbe-api/x\n", ".evil.example/hafbe-api/x",
    "@evil.example/hafbe-api/x", "/hafbe-api/x?u=https://evil.example",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_and_the_server_accept_the_same_report_links() -> None:
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    safe_link = re.search(r"function safeLink\(href\) \{.*?\n\}", script, re.S)
    assert safe_link
    links = [REPORTS + path for path in REPORT_LINKS + NOT_REPORT_LINKS] + ["https://evil.example/hafbe-api/witnesses"]
    probe = safe_link.group(0) + f"""
const config = {{frontend: {{url: "https://hive.blog"}}, resolver: null, reports: "{REPORTS}"}};
console.log(JSON.stringify({json.dumps(links)}.map(safeLink)));
"""
    done = subprocess.run(["node", "-e", probe], capture_output=True, text=True, check=True)
    expected = [REPORTS + path for path in REPORT_LINKS] + [None] * (len(NOT_REPORT_LINKS) + 1)
    assert json.loads(done.stdout) == expected
    for link, accepted in zip(links, expected, strict=True):
        reg = SourceRegistry("https://hive.blog", reports_url=REPORTS)
        reg.prepare({"report": "witnesses", "title": "Hive witnesses", "as_of": "2026-12-28T00:00:00Z", "link": link})
        source = reg.get(1)
        assert source and source.link == (accepted or ""), link


def test_reports_link_to_the_public_address_of_the_node() -> None:
    settings = Settings(haf_ai_url="http://haf-ai:8000/mcp", connect_url="https://node.example/haf-ai-api/mcp")
    assert settings.reports_url == REPORTS
    assert Settings(haf_ai_url="https://node.example:8443/mcp").reports_url == "https://node.example:8443"
    assert client(settings=settings).get("/api/config").json()["reports"] == REPORTS


PAGE_DOM = """
class El { constructor(tag) { this.tag = tag; this.kids = []; }
  replaceChildren() { this.kids = []; } append(...e) { this.kids.push(...e); } }
const els = {}, $ = (id) => els[id] ??= new El(id), document = {createElement: (tag) => new El(tag)};
const safeLink = (h) => h === "bad" ? null : h || null;
const show = (e) => typeof e === "string" ? e : e.tag === "a" ? `<${e.textContent} ${e.href} ${e.target ?? ""}>`
  : `${e.tag}${e.value ?? ""}(${e.kids.map(show).join("|")})`;
"""


def render(script: str) -> Any:
    """Runs `script` with the page's rendering functions and a minimal DOM; what it logs, from JSON."""
    source = (STATIC / "app.js").read_text(encoding="utf-8")
    functions = re.findall(r"^function (?:openInNewTab|render\w+)\(.*?\n\}", source, re.S | re.M)
    assert len(functions) == 4
    done = subprocess.run(["node", "-e", "\n".join([PAGE_DOM, *functions, script])], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return json.loads(done.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_citation_opens_the_post_or_leads_to_its_place_in_the_list() -> None:
    answer, ids = render("""
renderAnswer("Post [1], report [2], unlinked [3], unknown [4].", renderSources([
  {n: 1, title: "A post", author: "alice", link: "x"}, {n: 2, title: "Hive witnesses", author: "", link: "raw"},
  {n: 3, title: "Hive proposals", author: "", link: ""}, {n: 4, title: "A wrong link", author: "bob", link: "bad"},
], "sources"));
console.log(JSON.stringify([show($("answer").kids[0]), $("sources").kids.map((li) => [li.id, li.value])]));
""")
    assert answer == "p(Post |<[1] x _blank>|, report |<[2] #sources-2 >|, unlinked |<[3] #sources-3 >|, unknown |.)"
    assert ids == [["sources-1", 1], ["sources-2", 2], ["sources-3", 3]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("text", "shown"), [
    ("One.\nTwo.\n\nThree.", ["p(One.|br()|Two.)", "p(Three.)"]),
    ("Six:\n- a\n- b\nEnd.", ["p(Six:)", "ul(li(a)|li(b))", "p(End.)"]),
    ("- a\n\n- b\n\nEnd.", ["ul(li(a)|li(b))", "p(End.)"]),
    ("* a [1]\n• b", ["ul(li(a |<[1] x _blank>|)|li(b))"]),
    ("-5 HP\n- \n-- x", ["p(-5 HP|br()|- |br()|-- x)"]),
    ("Top:\n- 1. a [1]\n- 2. b\n\n3) c", ["p(Top:)", "ol(li1(a |<[1] x _blank>|)|li2(b)|li3(c))"]),
    ("- a\n1. b\n- 3.5 HBD\n2026. x", ["ul(li(a))", "ol(li1(b))", "ul(li(3.5 HBD))", "p(2026. x)"]),
    ("- <img src=x onerror=alert(1)>\n<b>x</b>", ["ul(li(<img src=x onerror=alert(1)>))", "p(<b>x</b>)"]),
])
def test_only_dashes_and_numbers_make_a_list(text: str, shown: list[str]) -> None:
    assert render(f"""
renderAnswer({json.dumps(text)}, new Map([[1, {{n: 1, title: "A post", author: "alice", link: "x"}}]]));
console.log(JSON.stringify($("answer").kids.map(show)));
""") == shown


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_source_shows_what_is_known_about_it() -> None:
    assert render("""
renderSources([
  {n: 1, title: "A post", author: "alice", link: "x", date: "2026-12-30", community: "HiveDevs (hive-139531)"},
  {n: 2, title: "Profile of @bob", author: "", link: "y", date: "", community: ""},
  {n: 3, title: "Hive witnesses", author: "", link: ""}, {n: 4, title: "A wrong link", author: "", link: "bad"},
], "found-list");
console.log(JSON.stringify($("found-list").kids.map((li) => [li.id, li.kids[0].tag,
  ...li.kids.map((k) => k.textContent)])));
""") == [
        ["found-list-1", "a", "A post", "@alice · 2026-12-30 · HiveDevs (hive-139531)"],
        ["found-list-2", "a", "Profile of @bob"],
        ["found-list-3", "span", "Hive witnesses"]]  # a report without a public address: named, not linked


def test_config_names_the_resolver_the_page_may_link_to() -> None:
    assert client().get("/api/config").json()["resolver"] is None
    settings = Settings(resolver_url="https://node.example/haf-ai-api")
    assert client(settings=settings).get("/api/config").json()["resolver"] == "https://node.example/haf-ai-api"


def test_security_headers_and_static_page() -> None:
    c = client()
    r = c.get("/")
    assert r.status_code == 200 and "<title>Ask Hive" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    for page in (r.text, c.get("/connect").text):  # nothing inline: the CSP forbids it
        assert not re.search(r"<script>|<style|\s(?:style|on\w+)=", page)
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/version").json() == "abc12345"


def test_the_script_and_the_styles_find_what_they_name() -> None:
    html, js, css = ((STATIC / name).read_text(encoding="utf-8") for name in ("index.html", "app.js", "style.css"))
    named = set(re.findall(r'\$\("([^"]+)"\)', js))
    assert len(named) > 20 and not named - set(re.findall(r'\sid="([^"]+)"', html))
    files = re.findall(r"url\(\"?([^)\"]+)", css)
    assert files and all(f.startswith("/static/") and client().get(f).status_code == 200 for f in files)


def test_both_pages_have_an_icon() -> None:
    c = client()
    for page in ("/", "/connect"):
        icons = re.findall(r'<link rel="icon" href="([^"]+)".* type="([^"]+)">', c.get(page).text)
        assert [kind for _, kind in icons] == ["image/png", "image/svg+xml"]
        for href, kind in icons:
            r = c.get(href)
            assert r.status_code == 200 and r.headers["content-type"] == kind


def test_connect_page_shows_the_hafai_address_and_is_linked() -> None:
    c = client(settings=Settings(haf_ai_url="https://node.example/haf-ai-api/mcp"))
    r = c.get("/connect")
    assert r.status_code == 200 and "<title>Ask Hive in your own Claude" in r.text
    assert r.text.count("https://node.example/haf-ai-api/mcp") == 2  # address box and CLI command
    assert "{{" not in r.text
    assert r.headers["content-security-policy"].startswith("default-src 'none'")
    assert "<script>" not in r.text and "onclick" not in r.text
    assert r.headers["cache-control"] == "no-cache"
    # connect.js needs its script tag and these ids; the buttons stay hidden until the script shows them.
    assert '<script src="/static/connect.js" defer></script>' in r.text
    copied = re.findall(r'<button type="button" data-copy="([a-z-]+)" aria-label="[^"]+" hidden>', r.text)
    assert copied == ["mcp-url", "cli-command"] and all(f'<code id="{i}">' in r.text for i in copied)
    assert 'id="copy-status"' in r.text
    js = c.get("/static/connect.js")
    assert js.status_code == 200 and 'getElementById("copy-status")' in js.text
    assert c.get("/static/connect.html").status_code == 404  # the template is not served raw
    assert 'href="/connect"' in c.get("/").text


def test_connect_page_prefers_connect_url_and_escapes_it() -> None:
    settings = Settings(haf_ai_url="http://internal:8000/mcp", connect_url='https://pub.example/mcp?a=1&b="2"')
    text = client(settings=settings).get("/connect").text
    assert "internal" not in text
    assert "https://pub.example/mcp?a=1&amp;b=&quot;2&quot;" in text and 'b="2"' not in text


def test_connect_url_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAF_AI_UI_HAF_AI_URL", "https://node.example/mcp")
    assert Settings.from_env().connect_url == "https://node.example/mcp"
    monkeypatch.setenv("HAF_AI_UI_CONNECT_URL", "https://pub.example/haf-ai-api/mcp/")
    assert Settings.from_env().connect_url == "https://pub.example/haf-ai-api/mcp"
    monkeypatch.setenv("HAF_AI_UI_CONNECT_URL", "javascript:alert(1)")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_host_allow_list() -> None:
    c = client(settings=Settings(allowed_hosts=("ask.example",)))
    assert c.get("/health").status_code == 400
    assert c.get("/health", headers={"host": "ask.example"}).status_code == 200
    assert c.get("/health", headers={"host": "127.0.0.1:8080"}).status_code == 200  # the healthcheck


def test_get_on_ask_is_not_allowed() -> None:
    assert client().get("/api/ask").status_code == 405


async def test_busy_when_concurrency_is_full() -> None:
    release = asyncio.Event()
    entered = asyncio.Event()

    async def held(messages: object) -> object:
        entered.set()
        await release.wait()
        return text_turn("none")

    class Held(ScriptedModel):
        async def turn(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                       on_text: Any = None) -> Any:
            return await held(messages)

    asker = make_asker(Held([]), FakeHafAi())
    app = create_app(Settings(max_concurrent=1), asker)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.1", 1))
    async with httpx.AsyncClient(transport=transport, base_url=f"http://{HOST}") as ac:
        first = asyncio.create_task(ac.post("/api/ask", json={"question": "one?"}, headers=ORIGIN))
        await entered.wait()
        second = await ac.post("/api/ask", json={"question": "two?"}, headers=ORIGIN)
        assert second.status_code == 503 and second.json()["error"]["code"] == "busy"
        release.set()
        assert (await first).status_code == 200
        entered.clear()
        release.set()
        third = await ac.post("/api/ask", json={"question": "three?"}, headers=ORIGIN)
        assert third.status_code == 200  # the slot was freed


@pytest.mark.parametrize("origin", [f"http://evil{HOST}", f"http://{HOST}.evil.com", f"http://{HOST}:9999",
                                    f"http://x@{HOST}"])
def test_origin_must_equal_the_host_exactly(origin: str) -> None:
    r = ask(client(), headers={"Origin": origin})
    assert r.status_code == 403


def test_deeply_nested_json_is_a_400() -> None:
    body = b'{"question": ' + b"[" * 3000 + b"]" * 3000 + b"}"
    r = client().post("/api/ask", content=body[:MAX_BODY_BYTES],
                      headers={**ORIGIN, "content-type": "application/json"})
    assert r.status_code in (400, 413)
    r = client().post("/api/ask", content=b"[" * 4000, headers={**ORIGIN, "content-type": "application/json"})
    assert r.status_code == 400


def test_a_visitor_cannot_spend_more_than_their_share() -> None:
    from haf_ai_ui.pricing import Usage

    usage = Usage(0, 16_000)  # $0.32 per call at opus output prices
    script = [tool_turn(("search_posts", {"query": "x"}), usage=usage, model="claude-opus-5-5"),
              text_turn("A [1].", usage=usage, model="claude-opus-5-5")] * 3
    limits = VisitorLimits(per_window=10, per_day=20)
    c = client(ScriptedModel(script, model_id="claude-opus-5-5"), cap=3.0, limits=limits)
    assert ask(c).status_code == 200  # the second call passes the $0.60 share (20% of $3)
    r = ask(c)
    assert r.status_code == 429 and r.json()["error"]["code"] == "per_day"
    assert limits.spent_today(PEER) == pytest.approx(0.64)
    other = ask(c, headers=ORIGIN)  # same peer: still refused
    assert other.status_code == 429


def test_untrusted_x_real_ip_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    c = client(limits=VisitorLimits(per_window=10, per_day=20))
    with caplog.at_level("WARNING"):
        ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.1"})
        ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.2"})
    assert sum("X-Real-IP ignored" in r.message for r in caplog.records) == 1


def test_a_visitor_is_not_cut_off_by_what_a_call_could_cost() -> None:
    from haf_ai_ui.pricing import Usage

    usage = Usage(0, 100)  # $0.002 per call at opus output prices
    script = [text_turn("Nothing found.", usage=usage, model="claude-opus-5-5")] * 2
    limits = VisitorLimits(per_window=10, per_day=20)
    c = client(ScriptedModel(script, model_id="claude-opus-5-5"), cap=3.0, limits=limits)
    assert ask(c).status_code == 200
    limits.charge(PEER, 0.597)  # $0.001 of the $0.60 share is left, less than any call's bound
    assert ask(c).status_code == 200
    assert ask(c).status_code == 429


def test_connect_page_is_served_with_a_slash_and_never_with_a_local_address() -> None:
    assert client().get("/connect/", follow_redirects=False).status_code == 200
    assert client().get("/api/config").json()["connect"] is True
    local = Settings(haf_ai_url="http://localhost:8000/mcp")
    assert client(settings=local).get("/connect").status_code == 404
    assert client(settings=local).get("/api/config").json()["connect"] is False


@pytest.mark.parametrize("url", [
    "https://localhost/mcp", "https://localhost./mcp", "https://a.localhost/mcp", "https://127.0.0.2/mcp",
    "https://127.1/mcp", "https://2130706433/mcp", "https://0x7f.1/mcp", "https://0.0.0.0/mcp",
    "https://[::ffff:127.0.0.1]/mcp", "https://[0:0:0:0:0:0:0:1]/mcp", "https://10.0.0.5/mcp",
    "https://192.168.1.2/mcp", "https://169.254.1.1/mcp", "https://[fe80::1]/mcp", "https://haf-ai:8000/mcp",
])
def test_no_connect_page_for_a_local_or_private_address(url: str) -> None:
    assert client(settings=Settings(haf_ai_url=url)).get("/connect").status_code == 404


@pytest.mark.parametrize("url", ["https://api.syncad.com/haf-ai/mcp", "https://8.8.8.8/mcp", "https://[2001:4860::8888]/mcp"])
def test_a_connect_page_for_a_public_address(url: str) -> None:
    assert client(settings=Settings(haf_ai_url=url)).get("/connect").status_code == 200


@pytest.mark.parametrize("bad", [
    "https://pub.example/mcp' ; rm -rf ~ '", "https://pub.example/a b", 'https://pub.example/"x"',
    "https://pub.example/a'b", "https://pub.example/x&calc&rem", "https://pub.example/%USERNAME%",
    "https://pub.example/$(id)", "https://pub.example/a;b", "https://pub.example/\u202emcp",
    "https://pub.example/a\x07b", "https://pub.example/a\x7fb",
])
def test_connect_url_must_not_hold_shell_characters(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("HAF_AI_UI_CONNECT_URL", bad)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_explore_links_favour_no_one() -> None:
    page = client().get("/").text
    groups = re.findall(r"<h3>.*?</ul>", page, re.S)
    assert len(groups) == 3
    for group in groups:
        links = re.findall(r'<li><a href="(https://[^"/]+[^"]*)" target="_blank" rel="noopener noreferrer">([^<]+)</a> '
                           r"<span>[^<]+</span></li>", group)
        assert len(links) == group.count("<li>") > 1
        names = [name for _, name in links]
        assert names == sorted(names, key=str.lower)


def test_static_files_are_revalidated() -> None:
    c = client()
    assert c.get("/static/connect.js").headers["cache-control"] == "no-cache"
    assert c.get("/").headers["cache-control"] == "no-cache"
    assert c.get("/api/config").headers["cache-control"] == "no-store"


def test_a_question_that_fails_after_spending_is_still_charged_to_the_visitor() -> None:
    def boom(messages: object) -> object:
        raise RuntimeError("bug")

    limits = VisitorLimits(per_window=5, per_day=20)
    asker = make_asker(ScriptedModel([tool_turn(("search_posts", {"query": "x"})), boom]), FakeHafAi(), cap=3.0)
    c = TestClient(create_app(Settings(git_hash="abc12345"), asker, limits=limits), client=(PEER, 50000))
    assert ask(c).status_code == 500
    # Both turns: the first one's cost and the failed second one's bound.
    assert limits.spent_today(PEER) == pytest.approx(asker.ledger.spent)
    assert asker.ledger.spent > asker.call_bound([], [])


TRUST_ALL = (ipaddress.ip_network("0.0.0.0/0"), ipaddress.ip_network("::/0"))


@pytest.mark.parametrize(("forward", "real_ip", "sent"), [
    (True, "198.51.100.7", "198.51.100.7"),
    (True, None, PEER),  # no proxy in front: the connecting address
    # An IPv6 visitor's /64, what HAF AI tells apart, not the whole address or the /56 key.
    (True, "2001:db8:1:2:3:4:5:6", "2001:db8:1:2::"),
    (True, "2001:db8:1:2::5%eth0", "2001:db8:1:2::"),  # no zone id passed on
    (True, "::ffff:198.51.100.8", "198.51.100.8"),
    (False, "198.51.100.7", None),
])
def test_the_visitor_address_goes_to_hafai_only_when_forwarding_is_on(
        forward: bool, real_ip: str | None, sent: str | None) -> None:
    hafai = FakeHafAi()
    c = client(settings=Settings(trusted_proxies=TRUST_ALL, forward_visitor_ip=forward), hafai=hafai)
    headers = {**ORIGIN, **({"X-Real-IP": real_ip} if real_ip else {})}
    assert ask(c, headers=headers).status_code == 200
    assert hafai.real_ips and set(hafai.real_ips) == {sent}
    assert set(hafai.list_real_ips) <= {None}  # tools/list never carries it


def test_an_untrusted_or_doubled_x_real_ip_is_not_forwarded() -> None:
    hafai = FakeHafAi()
    c = client(settings=Settings(forward_visitor_ip=True), hafai=hafai)
    assert ask(c, headers={**ORIGIN, "X-Real-IP": "198.51.100.7"}).status_code == 200
    assert set(hafai.real_ips) == {PEER}  # peer not trusted: its own address
    hafai = FakeHafAi()
    c = client(settings=Settings(trusted_proxies=TRUST_ALL, forward_visitor_ip=True), hafai=hafai)
    response = c.post("/api/ask", json={"question": "how do resource credits work"},
                      headers=[("Origin", f"http://{HOST}"), ("X-Real-IP", "198.51.100.7"),
                               ("X-Real-IP", "198.51.100.8")])
    assert response.status_code == 200
    assert set(hafai.real_ips) == {PEER}


@pytest.mark.parametrize("path", ["/static", "/api/config/", "/health/"])
def test_no_slash_redirects(path: str) -> None:
    # Behind the TLS proxy a redirect would point at http://.
    assert client().get(path, follow_redirects=False).status_code == 404


def test_the_logged_visitor_id_is_keyed(caplog: pytest.LogCaptureFixture) -> None:
    import hashlib

    with caplog.at_level("INFO", logger="haf_ai_ui.app"):
        assert ask(client()).status_code == 200
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("ask visitor="))
    assert hashlib.sha256(PEER.encode()).hexdigest()[:10] not in line


STREAM = {**ORIGIN, "accept": "text/event-stream"}


def stream_events(text: str) -> list[dict[str, Any]]:
    assert text.endswith("\n\n")
    return [json.loads(part.removeprefix("data: ")) for part in text.split("\n\n")[:-1]]


def test_the_page_gets_the_sources_found_before_the_answer() -> None:
    script = [tool_turn(SEARCH), text_turn("RCs regenerate [2]. Votes use mana [1].")]
    r = ask(client(ScriptedModel(list(script))), headers=STREAM)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-store, no-transform" and r.headers["x-accel-buffering"] == "no"
    assert "content-security-policy" in r.headers
    first, final = stream_events(r.text)
    assert list(first) == ["found"] and [s["n"] for s in first["found"]] == [1, 2, 3, 4]
    assert final["sources"][0] == {**first["found"][1], "n": 1}
    # The last event is what a caller that does not stream gets.
    assert final == ask(client(ScriptedModel(list(script)))).json() and final["status"] == "ok"


def test_a_refused_question_is_plain_json_for_the_page_too() -> None:
    r = ask(client(), "?", headers=STREAM)
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_question"


def test_an_unexpected_error_ends_the_stream_and_releases_the_visitor() -> None:
    def boom(messages: object) -> object:
        raise RuntimeError("secret detail")

    c = client(ScriptedModel([boom, boom]))
    for _ in range(2):
        r = ask(c, headers=STREAM)
        assert [e["error"]["code"] for e in stream_events(r.text)] == ["internal"] and "secret" not in r.text


async def test_a_visitor_who_leaves_is_released_and_charged_what_it_cost() -> None:
    release = asyncio.Event()

    class Slow(ScriptedModel):
        async def turn(self, *args: Any, **kwargs: Any) -> Any:
            await release.wait()
            return text_turn("none", model="claude-opus-5-5")

    asker = make_asker(Slow([]), FakeHafAi())
    charged: asyncio.Queue[float] = asyncio.Queue()
    limits = VisitorLimits(5, 20)
    limits.charge = lambda key, cost: charged.put_nowait(cost)  # type: ignore[method-assign]
    app = create_app(Settings(max_concurrent=1), asker, limits=limits)
    body = json.dumps({"question": "one?"}).encode()
    headers = {**STREAM, "host": HOST, "content-type": "application/json"}
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "path": "/api/ask", "raw_path": b"/api/ask", "query_string": b"", "scheme": "http",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
             "client": ("198.51.100.1", 1), "server": (HOST, 80)}
    inbox = [{"type": "http.request", "body": body, "more_body": False}, {"type": "http.disconnect"}]

    async def receive() -> dict[str, Any]:
        return inbox.pop(0)

    async def send(message: Any) -> None:
        pass

    await asyncio.wait_for(app(scope, receive, send), 5)
    assert charged.empty()  # still being answered
    release.set()
    assert await asyncio.wait_for(charged.get(), 5) == pytest.approx(1000 * 4e-6 + 100 * 20e-6)
    await asyncio.sleep(0)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.1", 1))
    async with httpx.AsyncClient(transport=transport, base_url=f"http://{HOST}") as ac:
        assert (await ac.post("/api/ask", json={"question": "two?"}, headers=ORIGIN)).status_code == 200


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("ending", "status", "hidden"), [
    ('{"status": "ok", "answer": "A [1]. B é.", "sources": [1]}', "Answer ready, with 1 source.", False),
    ('{"status": "ok", "answer": "A [1]. B é.", "sources": [1, 2], "questions_left": 1}',
     "Answer ready, with 2 sources. 1 question left for now.", False),
    ('{"status": "ok", "answer": "A [1]. B é.", "sources": [1], "questions_left": 3}',
     "Answer ready, with 1 source.", False),
    ('{"status": "refused", "answer": "Declined.", "questions_left": 0}', "Declined. No questions left for now.", True),
    ('{"status": "no_answer", "answer": "Nothing.", "questions_left": 2}', "Nothing. 2 questions left for now.", True),
    ('{"error": {"code": "internal", "message": "Went wrong."}}', "Went wrong.", True),
    ("", "Something went wrong. Please try again.", True),  # cut off
])
def test_the_page_lists_what_was_found_until_the_end(ending: str, status: str, hidden: bool) -> None:
    kept = '"no_answer"' in ending
    log, said, found_hidden, is_hidden, cls, disabled, start_hidden, form = page("""
const state = () => [$("status").textContent, $("found").hidden, $("result").hidden, $("status").className];
renderSources = (s, list) => {
  if (!s.length) return new Set();
  queueMicrotask(() => log.push([list, s.length, ...state()])); return new Set(s); };
renderAnswer = (text) => log.push([text]);
answerWith('data: {"found": [1, 2]}\\n\\n' + (ENDING ? "data: " + ENDING + "\\n\\n" : ""));
ask(submit).then(() => print([log, ...state(), $("ask-button").disabled, $("start").hidden,
  $("ask-form").className]));
""", ENDING=ending)
    assert log[0] == "focus asked-question" and ("focus ask-button" if hidden else "focus answer-heading") in log
    assert log[1] == ["found-list", 2, "Found 2 sources. Working on the answer…", False, True, "busy"]
    assert (["A [1]. B é."] in log) is not hidden
    assert (said, found_hidden, is_hidden, cls, disabled) == (status, not kept, hidden, "", False)
    assert form == ("docked" if kept or not hidden else "")  # in reach below an answer or a long list
    assert ("show status" in log) is hidden  # why there is no answer
    assert start_hidden is not hidden  # without an answer the form is back, with the question in it


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("budget_left", "left", "said", "disabled"), [
    (True, 5, "", False), (True, 2, "2 questions left for now.", False), (True, 0, "No questions left for now.", False),
    (False, 5, "The demo's daily budget is used up. It resets at 00:00 UTC.", True),
])
def test_the_page_opens_with_what_is_left(budget_left: bool, left: int, said: str, disabled: bool) -> None:
    config = client().get("/api/config").json() | {"budget_left": budget_left, "questions_left": left}
    assert page("""
$("ask-button").disabled = true;
globalThis.fetch = async () => new Response(JSON.stringify(CONFIG));
fillQuestion("from a link");
loadConfig().then(() => print([$("status").textContent, $("ask-button").disabled, $("hint").textContent === ""]));
""", CONFIG=config) == [said, disabled, disabled]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("reply", "closed"), [
    ({"error": {"code": "budget", "message": "Used up."}}, True), ({"status": "budget", "answer": "Used up."}, True),
    ({"error": {"code": "busy", "message": "Busy."}}, False), ({"status": "no_answer", "answer": "No."}, False),
])
def test_ask_stays_off_once_the_budget_is_used_up(reply: dict[str, Any], closed: bool) -> None:
    assert page("""
answerWith("data: " + JSON.stringify(REPLY) + "\\n\\n");
ask(submit).then(() => {
  fillQuestion("x");
  const out = [$("ask-button").disabled, $("hint").textContent === "", log[1]];
  answered.push({question: "one?", data: {answer: "A", sources: []}});
  showEarlier();
  $("earlier-list").children[0].click();
  print([...out, $("status").textContent]);  // why Ask is off
});
""", REPLY=reply | {"questions_left": 1}) == [closed, closed, "focus question" if closed else "focus ask-button",
                                                    "Used up." if closed else ""]


def left(c: TestClient) -> int:
    return c.get("/api/config").json()["questions_left"]


def test_the_page_is_told_how_many_questions_are_left() -> None:
    c = client(settings=Settings(per_10min=2, per_day=5))
    assert [left(c), left(c)] == [2, 2]  # looking counts nothing
    assert [ask(c).json()["questions_left"], ask(c).json()["questions_left"], left(c)] == [1, 0, 0]
    assert ask(c).status_code == 429
    model = ScriptedModel([text_turn("no source", model="claude-opus-5-5")])
    spent = client(model, settings=Settings(visitor_share=1e-6))
    assert ask(spent).json()["questions_left"] == left(spent) == 0  # questions left, but no money


@pytest.mark.parametrize("stream", [False, True])
def test_a_question_our_side_fails_is_not_counted(stream: bool) -> None:
    c = client(hafai=FakeHafAi(down=True), settings=Settings(per_10min=2))
    counted = []
    for _ in range(4):
        r = ask(c, headers=STREAM if stream else ORIGIN)
        assert (stream_events(r.text)[-1] if stream else r.json())["status"] == "unavailable"
        counted.append(left(c))
    assert counted == [2, 2, 1, 0]  # but endless retries are
    assert ask(c).status_code == 429


@pytest.mark.parametrize(("billed", "after"), [(True, 4), (False, 5)])
def test_a_failed_question_that_may_have_cost_something_is_counted(billed: bool, after: int) -> None:
    def fail(messages: object) -> Any:
        raise ModelError("timeout", maybe_billed=billed)

    c = client(ScriptedModel([fail], model_id="claude-opus-5-5"))
    assert ask(c).json()["status"] == "unavailable" and left(c) == after


def test_a_question_the_budget_stops_at_no_cost_is_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Asker, "can_start", lambda self: True)  # others spent the rest since it was asked
    c = client(ScriptedModel([], model_id="claude-opus-5-5"), cap=1e-6)
    assert ask(c).json()["status"] == "budget" and left(c) == 5


def page(script: str, **values: Any) -> Any:
    """Runs the whole app.js on stand-in elements, then `script`; what it prints, from JSON."""
    source = (STATIC / "app.js").read_text(encoding="utf-8").replace('"use strict";', "")
    done = subprocess.run(["node", "-e", "\n".join([
        *(f"const {k} = {json.dumps(v)};" for k, v in values.items()), PAGE_STUB, source, script,
    ])], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


PAGE_STUB = """
const els = {}, log = [], submit = {preventDefault() {}}, on = {};
const listen = (id) => (type, f) => { on[id + " " + type] = f; };
globalThis.document = {addEventListener: listen("page"), querySelector: () => $("explore-link"),
  createElement: () => ({append() {}, addEventListener(type, f) { this[type] = f; }}),
  getElementById: (id) => els[id] ??= {
  id, addEventListener: listen(id), hidden: ["result", "asked", "found"].includes(id),
  value: "a question", textContent: "", className: "",
  children: [], append() {}, replaceChildren(...kids) { this.children = kids; },
  focus() { log.push("focus " + id); }, scrollIntoView() { log.push("show " + id); },
  requestSubmit() { log.push("submit"); }}};
globalThis.location = {origin: "https://ask.example", pathname: "/", search: "", hash: ""};
globalThis.history = {replaceState(state, title, url) { location.hash = new URL(url, location.origin).hash; }};
globalThis.window = {isSecureContext: true, addEventListener: listen("window")};
Object.defineProperty(globalThis, "navigator", {value: {clipboard: {writeText: async (t) => log.push(t)}}});
globalThis.matchMedia = () => ({matches: true});
const print = (v) => console.log(JSON.stringify(v));
const answerWith = (text) => { globalThis.fetch = async () => new Response(new ReadableStream({start(c) {
  for (const b of new TextEncoder().encode(text)) c.enqueue(new Uint8Array([b]));  // split inside characters, events
  c.close();
}})); };
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_shared_link_fills_the_box_and_never_asks() -> None:
    question = "What is 100% APR & \"HBD\"? é #1"
    link, shown, hint, log = page("""
globalThis.fetch = () => log.push("ASKED");
$("asked-question").textContent = QUESTION;
copyLink().then(() => {
  const link = log.pop();
  location.hash = new URL(link).hash;
  followHash();
  print([link, $("question").value, $("hint").textContent, log]);
});
""", QUESTION=question)
    assert link.startswith("https://ask.example/#q=What%20is") and "?" not in link
    assert (shown, log) == (question, ["focus question"]) and hint.startswith("Press Ask")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("hash_", "value"), [
    ("#q=%", "a question"), ("#q=%20", "a question"), ("#explore", "a question"), ("", "a question"),
    ("#q=" + "x" * 900, "x" * 500), ("#q=%3Cimg%20src%3Dx%3E", "<img src=x>"),
    ("#q=one%0A%0A%0Atwo%20%E2%80%AE%E2%80%8B%20three", "one two three"),
])
def test_an_odd_link_does_no_harm(hash_: str, value: str) -> None:
    assert page("""
location.hash = HASH; followHash(); print([$("question").value, Boolean($("explore").open)]);
""", HASH=hash_) == [value, hash_ == "#explore"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_link_opened_while_a_question_is_answered_changes_nothing() -> None:
    assert page("""
$("status").className = "busy"; location.hash = "#q=other"; followHash(); print([$("question").value, log]);
""") == ["a question", []]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_enter_sends() -> None:
    assert page("""
const press = (e) => sendOnEnter({key: "Enter", ...e, preventDefault() { log.push("no new line"); }});
const tried = (e) => { log.length = 0; press(e); return [...log]; };
const out = [tried({}), tried({shiftKey: true}), tried({isComposing: true}), tried({keyCode: 229}), tried({key: "a"}),
  tried({repeat: true})];
$("ask-button").disabled = true; out.push(tried({}));
print(out);
""") == [["no new line", "submit"], [], [], [], [], ["no new line"], ["no new line"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_is_wired_from_a_shared_link_to_the_next_question() -> None:
    config = {"frontend": {"name": "F", "url": "https://f.example"}, "reports": "", "connect": True,
              "budget_left": True, "limits": {"per_10min": 5, "per_day": 20}, "model": {"kind": "claude"},
              "questions_left": 5}
    answer = {"status": "ok", "answer": "Yes [1].", "questions_left": 4, "sources": [
        {"n": 1, "title": "T", "author": "a", "link": "https://f.example/@a/b", "date": "", "community": ""}]}
    assert page("""
const seen = [], see = () => seen.push(["start", "examples", "asked", "result", "actions", "ask-form"]
  .filter((id) => !$(id).hidden).join(" ") + " | " + $("question").value);
const go = (hash) => { location.hash = hash; on["window hashchange"](); };
(async () => {
  $("explore").open = true;
  location.hash = "#q=first";
  globalThis.fetch = async () => Response.json(CONFIG);
  on["page DOMContentLoaded"]();
  await new Promise((done) => setTimeout(done, 20));
  const out = [$("question").value, location.hash, $("ask-button").disabled, $("explore").open];
  answerWith("data: " + JSON.stringify(ANSWER) + "\\n\\n");
  const asked = on["ask-form submit"](submit);
  see();
  go("#q=busy");
  await asked;
  see();
  go("#sources-1"); go("");
  see();
  on["edit click"]();
  see();
  on["examples click"]({target: {closest: () => ({lastElementChild: {textContent: "an example"}})}});
  on["examples click"]({target: {closest: () => null}});  // between two examples
  out.push($("question").value, $("hint").textContent.slice(0, 9));
  on["question input"]();
  out.push($("hint").textContent);
  go("#q=second");
  out.push($("question").value, $("result").hidden);
  on["explore-link click"]();
  out.push($("explore").open, "question keydown" in on, "copy-link click" in on, "copy-answer click" in on);
  print([out, seen]);
})();
""", CONFIG=config, ANSWER=answer) == [
        ["first", "", False, False, "an example", "Press Ask", "", "second", False, True, True, True, True],
        ["asked | first", *["asked result actions ask-form | "] * 2, "asked result actions ask-form | first"],
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_earlier_answers_can_be_read_again_and_copied() -> None:
    config = {"frontend": {"name": "F", "url": "https://f.example"}, "reports": ""}
    assert page("""
config = CONFIG;
const say = (reply) => answerWith("data: " + JSON.stringify(reply) + "\\n\\n");
const reply = (n) => ({status: "ok", answer: "Answer " + n + " [1].", sources: [
  {n: 1, title: "T" + n, author: "a", link: "https://f.example/@a/" + n}, {n: 2, title: "R", author: "", link: ""},
  {n: 3, title: "W", author: "b", link: "https://wrong.example/"}]});
const earlier = () => [$("earlier").hidden, ...$("earlier-list").children.map((b) => b.textContent)];
const send = async (question, answer) => {
  say(answer);
  $("question").value = question;
  await ask(submit);
  return earlier();
};
(async () => {
  const out = [await send("one?", reply(1)), await send("two?", reply(2)),
    await send("lost?", {status: "no_answer", answer: "No."})];
  renderAnswer = (text) => log.push(text);
  renderSources = (sources) => { log.push(sources[0].title); return new Set(sources); };
  $("found").hidden = false;
  $("ask-form").className = "";
  log.length = 0;
  $("earlier-list").children[0].click();
  out.push($("asked-question").textContent, $("result").hidden, earlier(), $("found").hidden, $("ask-form").className,
    $("question").placeholder);
  await copyAnswer();
  out.push($("status").textContent);
  navigator.clipboard.writeText = async () => { throw new Error("not allowed"); };
  await copyAnswer();
  print([...out, $("status").textContent, log]);
})();
""", CONFIG=config) == [
        [True], [False, "one?"], [False, "one?", "two?"], "one?", False, [False, "two?"], True, "docked",
        "Ask another question", "Answer copied, with its sources.", "Could not copy.",
        ["T1", "Answer 1 [1].", "focus asked-question",
         "one?\n\nAnswer 1 [1].\n\n[1] T1 https://f.example/@a/1\n[2] R\n[3] W"],
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_logo_leads_to_the_start_and_keeps_the_answers() -> None:
    assert page("""
globalThis.scrollTo = (x, y) => log.push(["scroll", x, y]);
globalThis.fetch = async () => { throw new Error("offline"); };
on["page DOMContentLoaded"]();
const parts = ["start", "examples", "asked", "result", "found", "earlier"];
const state = () => [parts.filter((id) => !$(id).hidden).join(" "),
  $("ask-form").className, $("status").textContent];
const click = (keys) => {
  log.length = 0;
  on["home click"]({...keys, preventDefault() { log.push("stays"); }});
  return [...log];
};
answered.push({question: "one?", data: {answer: "A", sources: []}});
showAnswer(answered[0]);
closed = "Used up.";
$("found").hidden = false;
const out = [click({ctrlKey: true}), click({metaKey: true}), click({shiftKey: true})];
$("status").className = "busy"; out.push(click({})); $("status").className = "";
out.push(state()[0], click({}), state(), $("earlier-list").children.map((b) => b.textContent));
print(out);
""") == [[], [], [], [], "asked result found", ["stays", ["scroll", 0, 0]],
             ["start examples earlier", "", "Used up."], ["one?"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_what_cannot_be_asked_or_copied_is_said() -> None:
    assert page("""
(async () => {
  globalThis.fetch = () => log.push("ASKED");
  $("question").value = " a ";
  await ask(submit);
  $("asked-question").textContent = "cut inside a sign \\ud83d";
  await copyLink();
  print([$("hint").textContent, $("status").textContent, log]);
})();
""") == ["Please type a question.", "Could not copy.", ["focus question"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("secure", [True, False])
def test_copying_is_offered_only_where_it_works(secure: bool) -> None:
    assert page("""
window.isSecureContext = SECURE;
globalThis.fetch = async () => { throw new Error("offline"); };
on["page DOMContentLoaded"]();
print([$("copy-link").hidden, $("copy-answer").hidden]);
""", SECURE=secure) == [not secure] * 2


def test_the_examples_never_name_an_app_and_both_pages_have_a_preview() -> None:
    c = client()
    examples = re.search(r'id="examples".*?</div>', c.get("/").text, re.S)
    assert examples and examples.group(0).count("<button") == 4
    # The last part of an example is what fills the box.
    assert len(re.findall(r"\?</span></button>", examples.group(0))) == 4
    explored = re.findall(r'noreferrer">([^<]+)</a> <span>', c.get("/").text)
    assert len(explored) > 10
    assert not [name for name in explored if name not in ("HAF", "Hive") and name in examples.group(0)]
    meta = r'<meta (?:name="description"|property="og:(?:title|description|type)") content="[^"{]+">'
    assert [len(re.findall(meta, c.get(path).text)) for path in ("/", "/connect")] == [4, 4]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_new_question_clears_what_the_last_one_left() -> None:
    assert page("""
const reply = {status: "no_answer", answer: "No.", questions_left: 4};
answerWith("data: " + JSON.stringify(reply) + "\\n\\n");
(async () => {
  $("found-heading").textContent = "Found so far";
  await ask(submit);
  const out = [$("found-heading").textContent];
  $("found").hidden = $("result").hidden = false;
  $("earlier").hidden = false;
  const asked = ask(submit);
  out.push($("found").hidden, $("result").hidden, $("earlier").hidden);
  await asked;
  print(out);
})();
""") == ["Found, but not an answer", True, True, True]
