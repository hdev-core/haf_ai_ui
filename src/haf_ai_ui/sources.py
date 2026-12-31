"""Posts, profiles, communities and reports the model has seen, numbered, with links the server checks.

The model never sees a URL: every one of them in a tool result gets a source number instead of HAF
AI's `link` and `citation` fields, and the model cites those numbers. Only numbered sources can be
cited. A profile's link is `<front end>/@account` and a community's
`<front end>/trending/hive-NNNNNN`, from a name of the right shape. A post's link is
`<front end>/@author/permlink`, built here from an author and permlink that passed the same shape
checks HAF AI applies, or, with a resolver set, the signed
`<resolver>/go/@author/permlink?c=haf-ai-ui&s=...` link HAF AI returned for that same post, taken
only when it matches that form exactly. A report (witnesses, proposals, network figures) is one
source; its link is the raw report HAF AI names, taken only at `reports_url`, the HAF AI node's own
address, in the form REPORT_LINK_RE allows. Otherwise the report is listed without a link.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .text import strip_links

# The shapes HAF AI accepts (haf_ai/src/haf_ai/ids.py). \A and \Z: `$` matches before a final newline.
ACCOUNT_RE = re.compile(r"\A[a-z][a-z0-9.-]{1,15}\Z")
COMMUNITY_RE = re.compile(r"\Ahive-[0-9]{1,10}\Z")
PERMLINK_RE = re.compile(r"\A[a-z0-9][a-z0-9_.-]{0,255}\Z")
# Fields that carry URLs; the model gets source numbers instead.
URL_FIELDS = frozenset({"link", "citation", "url", "parent_link", "resolved_from"})
# At most this many items of any list reach the model, and each post text at most TEXT_CHARS.
LIST_LIMIT = 8
# A report is short rows of figures, and a cut one would not match its total: HAF AI sends 41 at most.
REPORT_ROWS = 50
TEXT_CHARS = 1500
SHORT_TEXT_CHARS = 400
# A community's own description and its rules, each: HAF AI allows 2,000 characters, and in a
# non-Latin script that much can push the next model call's cost bound past a visitor's share.
COMMUNITY_TEXT_CHARS = 600
MAX_RESULT_CHARS = 12_000
# The path of a raw report on the node (static/app.js safeLink has the same).
REPORT_LINK_RE = re.compile(
    r"\A/(?:hafbe-api|haf-stats-api|hafah-api)(?:/[a-z0-9][a-z0-9.-]{0,40}){1,5}(?:\?[A-Za-z0-9=&%+._-]{1,300})?\Z"
)
MAX_SOURCES = 40
TITLE_CHARS = 200
COMMUNITY_TITLE_CHARS = 60
DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}(?=T|\Z)")


def is_post_id(author: object, permlink: object) -> bool:
    return (
        isinstance(author, str)
        and isinstance(permlink, str)
        and bool(ACCOUNT_RE.match(author))
        and bool(PERMLINK_RE.match(permlink))
    )


@dataclass(frozen=True)
class Source:
    n: int
    author: str  # "" for a profile, a community or a report: nobody wrote it as a post
    permlink: str
    title: str
    link: str
    date: str = ""  # a post's only: a report has its own in the title
    community: str = ""

    def public(self) -> dict[str, Any]:
        return {"n": self.n, "title": self.title, "author": self.author, "link": self.link,
                "date": self.date, "community": self.community}


def _plain(text: str, limit: int) -> str:
    # Titles are user-written: shown as link labels, so web addresses in them are removed too,
    # also one that only the cut makes ("evil.community").
    return strip_links(strip_links(text[: limit * 4])[:limit])


def _community_label(community: str, title: object) -> str:
    # With the id: titles are free text, and any community can take another's.
    shown = _plain(title, COMMUNITY_TITLE_CHARS) if isinstance(title, str) else ""
    return f"{shown} ({community})" if shown else community


def _sanitise(value: Any, text_chars: int, list_limit: int) -> Any:
    if isinstance(value, dict):
        caps = {"text": text_chars, "description": COMMUNITY_TEXT_CHARS, "rules": COMMUNITY_TEXT_CHARS}
        return {
            k: (v[: caps[k]] if k in caps and isinstance(v, str) else _sanitise(v, text_chars, list_limit))
            for k, v in value.items()
            if k not in URL_FIELDS
        }
    if isinstance(value, list):
        return [_sanitise(v, text_chars, list_limit) for v in value[:list_limit]]
    return value


# The client tag HAF AI's resolver counts this page's clicks under (one of its fixed list).
CLIENT_TAG = "haf-ai-ui"
# HAF AI's link signature: 12 base64url characters (haf_ai/src/haf_ai/citations.py).
SIGNATURE_RE = re.compile(r"\A[A-Za-z0-9_-]{12}\Z")


class SourceRegistry:
    """`resolver_url`: a HAF AI citation resolver (that HAF AI's address). Its tool results then
    carry signed `/go` links, which count the click and redirect to its front end; a post's link
    is that signed link when it has exactly the expected form for the post, otherwise (or with no
    resolver) `frontend_url`'s direct link. Only the signature is taken from a tool result: the
    rest of the link must equal what is built here from the checked post id."""

    def __init__(self, frontend_url: str, resolver_url: str = "", reports_url: str = ""):
        self.frontend_url = frontend_url.rstrip("/")
        self.resolver_url = resolver_url.rstrip("/")
        self.reports_url = reports_url
        self._by_id: dict[tuple[str, str], Source] = {}  # a "/" starts no author: the others' keys
        self._by_n: dict[int, Source] = {}
        self._signed: dict[tuple[str, str], str] = {}

    def numbers(self) -> set[int]:
        return set(self._by_n)

    def public(self) -> list[dict[str, Any]]:
        """Every source found so far, in the order of its number."""
        return [s.public() for s in self._by_n.values()]

    def get(self, n: int) -> Source | None:
        return self._by_n.get(n)

    def _add(self, key: tuple[str, str], title: str, link: str, author: str = "", permlink: str = "",
             date: str = "", community: str = "") -> int | None:
        known = self._by_id.get(key)
        if known is not None:
            return known.n
        if len(self._by_n) >= MAX_SOURCES:
            return None
        n = len(self._by_n) + 1
        self._by_id[key] = self._by_n[n] = Source(n, author, permlink, title, link, date, community)
        return n

    def _add_item(self, item: dict[str, Any]) -> int | None:
        """The source number of a post, a profile or a community; None for anything else. A post
        names its community and a team member its account: only the counts of a profile or a
        community itself mark one."""
        author, permlink, account, community = (
            item.get(k) for k in ("author", "permlink", "account", "community")
        )
        title = item.get("title")
        shown = _plain(title, TITLE_CHARS) if isinstance(title, str) else ""
        if isinstance(author, str) and isinstance(permlink, str) and is_post_id(author, permlink):
            date = DATE_RE.match(str(item.get("created")))
            place = ""
            if isinstance(community, str) and COMMUNITY_RE.match(community):
                place = _community_label(community, item.get("community_title"))
            return self._add(
                (author, permlink), shown or f"Reply by @{author}", self._link(author, permlink), author, permlink,
                date.group() if date else "", place,
            )
        if "followers" in item and isinstance(account, str) and ACCOUNT_RE.match(account):
            return self._add(("/@", account), f"Profile of @{account}", f"{self.frontend_url}/@{account}")
        if "subscribers" in item and isinstance(community, str) and COMMUNITY_RE.match(community):
            link = f"{self.frontend_url}/trending/{community}"
            return self._add(("/trending", community), f"Community: {_community_label(community, title)}", link)
        return None

    def _link(self, author: str, permlink: str) -> str:
        return self._signed.get((author, permlink)) or f"{self.frontend_url}/@{author}/{permlink}"

    def _collect_signed(self, value: Any) -> None:
        """Remember HAF AI's signed links, read before `_sanitise` drops the URL fields."""
        if isinstance(value, dict):
            author, permlink, link = value.get("author"), value.get("permlink"), value.get("link")
            if is_post_id(author, permlink) and isinstance(link, str):
                prefix = f"{self.resolver_url}/go/@{author}/{permlink}?c={CLIENT_TAG}&s="
                if link.startswith(prefix) and SIGNATURE_RE.match(link[len(prefix) :]):
                    self._signed[(value["author"], value["permlink"])] = link
            for v in value.values():
                self._collect_signed(v)
        elif isinstance(value, list):
            for v in value:
                self._collect_signed(v)

    def _number(self, value: Any) -> Any:
        if isinstance(value, dict):
            out = {k: self._number(v) for k, v in value.items()}
            n = self._add_item(value)
            if n is not None:
                out["source"] = n
            return out
        if isinstance(value, list):
            return [self._number(v) for v in value]
        return value

    def _report(self, data: dict[str, Any]) -> str:
        """A report whole, as one source, or not at all: rows left out would make its totals wrong."""
        shaped = _sanitise(data, TEXT_CHARS, REPORT_ROWS)
        content = json.dumps(shaped, ensure_ascii=False)
        if len(content) > MAX_RESULT_CHARS:
            return json.dumps({"error": "result too large to show: ask for fewer rows"})
        link = data.get("link")
        path = link.removeprefix(self.reports_url) if self.reports_url and isinstance(link, str) else ""
        # With its date: the same report read on another day has other figures.
        title = f"{_plain(data['title'], TITLE_CHARS)} ({str(data.get('as_of'))[:10]})"
        n = self._add(("/report", content), title, f"{self.reports_url}{path}" if REPORT_LINK_RE.match(path) else "")
        return content if n is None else json.dumps({**shaped, "source": n}, ensure_ascii=False)

    def prepare(self, data: dict[str, Any]) -> str:
        """A tool result as the model sees it: no URLs, trimmed to size, sources numbered."""
        if isinstance(data.get("report"), str) and isinstance(data.get("title"), str):
            return self._report(data)
        if self.resolver_url:
            self._collect_signed(data)
        shaped = _sanitise(data, TEXT_CHARS, LIST_LIMIT)
        if len(json.dumps(shaped, ensure_ascii=False)) > MAX_RESULT_CHARS:
            shaped = _sanitise(data, SHORT_TEXT_CHARS, LIST_LIMIT)
        limit = LIST_LIMIT
        while limit > 1 and len(json.dumps(shaped, ensure_ascii=False)) > MAX_RESULT_CHARS:
            limit //= 2
            shaped = _sanitise(data, SHORT_TEXT_CHARS, limit)
        if len(json.dumps(shaped, ensure_ascii=False)) > MAX_RESULT_CHARS:
            # Still too big (one huge non-text field): say so rather than send a cut-off JSON.
            # Nothing is numbered, so no post the model did not see can be cited.
            return json.dumps({"error": "result too large to show"})
        return json.dumps(self._number(shaped), ensure_ascii=False)
