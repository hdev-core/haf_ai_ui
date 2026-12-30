"""Answer cleaning and source numbering."""

from __future__ import annotations

import json
import time

import pytest
from conftest import fixture

from haf_ai_ui.sources import (
    COMMUNITY_TITLE_CHARS,
    MAX_RESULT_CHARS,
    MAX_SOURCES,
    SourceRegistry,
    _community_label,
    is_post_id,
)
from haf_ai_ui.text import MAX_ANSWER_CHARS, clean_answer, strip_links


@pytest.mark.parametrize(
    "text",
    [
        "see https://evil.example/a?b=c now [1]",
        "see http://evil.example now [1]",
        "see [click](https://evil.example/x) now [1]",
        "see ![img](https://evil.example/x.png) now [1]",
        "see www.evil.example now [1]",
        "see evil.com/path now [1]",
        "see (peakd.com) now [1]",
        "see EVIL.COM. now [1]",
        "see mailto:x@evil.example now [1]",
        "see ftp://evil.example now [1]",
        "see hxxps://evil.example now [1]",
    ],
)
def test_links_are_removed(text: str) -> None:
    answer, cited = clean_answer(text, {1})
    assert "evil" not in answer.lower() and "peakd" not in answer
    assert answer.startswith("see") and cited == [1]


@pytest.mark.parametrize(
    "text",
    ["Version 1.28.11 shipped [1].", "It costs 3.5 HBD, e.g. for fees [1].", "Use @alice's post [1].",
     "Numbers 192.168 and 10.5% stay [1]."],
)
def test_ordinary_text_is_kept(text: str) -> None:
    assert clean_answer(text, {1})[0] == text


@pytest.mark.parametrize(("text", "shown"), [
    ("- **Photography** (hive-1) is one [1].", "- Photography (hive-1) is one [1]."),
    ("**All of it [1].**", "All of it [1]."),
    ("- **evil.com reset (5 Dec):** a joke [1].", "- reset (5 Dec): a joke [1]."),
    ("see **[x]**(https://evil.example/a) now [1]", "see x now [1]"),
    ("2**3 is 8, a * b, 5 ** 2 and *one* [1].", "2**3 is 8, a * b, 5 ** 2 and *one* [1]."),
    ("5 ** 2** x [1].", "5 ** 2** x [1]."),
    ("2**3 is 8 and 2**4 is 16 [1].", "2**3 is 8 and 2**4 is 16 [1]."),
    ("call f(**a) or **/x.py or x **2 [1].", "call f(**a) or **/x.py or x **2 [1]."),
    ("**\ud558\uc774\ube0c**\ub294 [1].", "\ud558\uc774\ube0c\ub294 [1]."),
    ("\u3053\u308c\u306f**\u91cd\u8981**\u3067\u3059 [1].", "\u3053\u308c\u306f\u91cd\u8981\u3067\u3059 [1]."),
    ("***Both*** and **two** [1].", "Both and two [1]."),
    ("[quote] hi [/quote] there [1].", "hi there [1]."),
])
def test_bold_marks_are_removed(text: str, shown: str) -> None:
    assert clean_answer(text, {1})[0] == shown


def test_citations_are_filtered_and_ordered() -> None:
    answer, cited = clean_answer("A [3]. B [1; 3, 7]. C [7]. D [2,2].", {1, 2, 3})
    assert answer == "A [1]. B [2][1]. C. D [3][3]."  # numbered as they come
    assert cited == [3, 1, 2]


def test_a_citation_cut_off_with_a_long_answer_is_not_listed() -> None:
    answer, cited = clean_answer("A [2]. " + "word " * (MAX_ANSWER_CHARS // 5) + "B [1].", {1, 2})
    assert answer.startswith("A [1].") and cited == [2]


def test_what_cleaning_leaves_is_no_new_citation() -> None:
    # The empty brackets go after the citations were checked.
    assert clean_answer("A [()7]. B [()2]. C [1].", {1, 2}) == ("A . B [1]. C [2].", [2, 1])


def test_control_and_invisible_characters_are_removed() -> None:
    answer, _ = clean_answer("a​b‮c\x00d [1]", {1})
    assert answer == "abcd [1]"


def test_answer_length_is_capped() -> None:
    answer, _ = clean_answer("word " * 5000 + "[1]", {1})
    assert len(answer) <= MAX_ANSWER_CHARS + 2


@pytest.mark.parametrize(
    "hostile",
    ["a." * 20000, "[" * 20000 + "](", "[1," * 20000, "x" * 40000 + ".com", ("a-" * 30 + ".") * 2000,
     "](" * 20000, "![" * 20000, "**" * 20000, "**a" * 13000],
)
def test_cleaning_stays_fast_on_hostile_text(hostile: str) -> None:
    start = time.perf_counter()
    clean_answer(hostile, {1})
    assert time.perf_counter() - start < 1.0


def test_registry_numbers_posts_and_builds_links() -> None:
    reg = SourceRegistry("https://hive.blog/")
    data = fixture("get_discussion")["result"]["structuredContent"]
    shown = json.loads(reg.prepare(data))
    assert shown["post"]["source"] == 1
    assert [r["source"] for r in shown["replies"]] == [2, 3, 4]
    first = reg.get(1)
    assert first and first.link == "https://hive.blog/@hiveio/announcing-the-launch-of-hive-blockchain"
    reply = reg.get(2)
    assert reply and reply.title.startswith("Reply by @")
    # The same post again keeps its number.
    again = json.loads(reg.prepare({"posts": [{"author": "hiveio", "permlink": first.permlink, "title": "x"}]}))
    assert again["posts"][0]["source"] == 1


def test_a_post_has_its_date_and_community() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare(content("search_posts"))
    first = reg.public()[0]
    assert (first["date"], first["community"]) == ("2025-08-13", "Olio di Balena (hive-146620)")
    post = {"author": "alice", "title": "x"}
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"posts": [
        {**post, "permlink": "a", "created": "yesterday", "community": "photography", "community_title": "Hive"},
        {**post, "permlink": "b", "created": None, "community": "hive-1", "community_title": "Win at evil.com " * 20},
        {**post, "permlink": "c", "created": "2026-12-30<b>", "community": "hive-2"},
    ]})
    assert [(s["date"], s["community"][-8:]) for s in reg.public()] == [("", ""), ("", "(hive-1)"), ("", "hive-2")]
    assert "evil" not in reg.public()[1]["community"] and len(reg.public()[1]["community"]) < 80


def content(name: str) -> dict:
    return fixture(name)["result"]["structuredContent"]


def test_profiles_and_communities_are_numbered_and_linked_to_the_front_end() -> None:
    reg = SourceRegistry("https://hive.blog/", "https://node.example/haf-ai-api")
    profile = json.loads(reg.prepare(content("get_account")))
    listed = json.loads(reg.prepare(content("communities")))
    one = json.loads(reg.prepare(content("communities_one")))
    assert profile["source"] == 1 and "link" not in profile and "citation" not in profile
    assert [c["source"] for c in listed["communities"]] == list(range(2, 2 + len(listed["communities"])))
    (devs,) = one["communities"]
    # The team's accounts were named, not read: only the community itself is a source.
    assert len(devs["team"]) == 8 and not any("source" in member for member in devs["team"])
    assert reg.numbers() == set(range(1, devs["source"] + 1))
    shown = [reg.get(n) for n in (1, 2, devs["source"])]
    assert [s and (s.title, s.author, s.link) for s in shown] == [
        ("Profile of @gtg", "", "https://hive.blog/@gtg"),
        ("Community: Photography Lovers (hive-194913)", "", "https://hive.blog/trending/hive-194913"),
        ("Community: HiveDevs (hive-139531)", "", "https://hive.blog/trending/hive-139531"),
    ]
    assert json.loads(reg.prepare(content("get_account")))["source"] == 1  # again: the same number


def test_long_community_texts_are_cut() -> None:
    texts = {"description": "d" * 2000, "rules": "r" * 2000, "about": "a" * 300}
    data = {"communities": [{"community": "hive-1234567890", "subscribers": 1, "title": "T", **texts}]}
    (shown,) = json.loads(SourceRegistry("https://hive.blog").prepare(data))["communities"]
    assert (len(shown["description"]), len(shown["rules"]), len(shown["about"])) == (600, 600, 300)
    assert shown["source"] == 1


def test_each_profile_has_its_own_number() -> None:
    reg = SourceRegistry("https://hive.blog")
    for account in ("alice", "bob"):
        reg.prepare({"account": account, "followers": 1})
    assert [s.link for n in (1, 2) if (s := reg.get(n))] == ["https://hive.blog/@alice", "https://hive.blog/@bob"]


def test_a_post_answered_is_not_a_source_until_it_is_read() -> None:
    reg = SourceRegistry("https://hive.blog")
    shown = json.loads(reg.prepare(content("get_account_replies")))
    assert [p["source"] for p in shown["posts"]] == [1, 2, 3] == sorted(reg.numbers())
    assert all(isinstance(p["in_reply_to"], str) for p in shown["posts"])


@pytest.mark.parametrize("item", [
    {"account": "../evil", "followers": 1}, {"account": "Alice", "followers": 1}, {"account": ["a"], "followers": 1},
    {"account": "alice", "role": "mod"}, {"community": "hive-1/../x", "subscribers": 1},
    {"community": "hive-1\n", "subscribers": 1}, {"community": 7, "subscribers": 1}, {"community": "hive-139531"},
    {"author": "Alice", "permlink": "p", "community": "hive-139531"},
])
def test_nothing_else_becomes_a_source(item: dict) -> None:
    reg = SourceRegistry("https://hive.blog")
    assert "source" not in json.loads(reg.prepare({"items": [item]}))["items"][0] and not reg.numbers()


def test_a_community_title_cannot_carry_an_address_and_may_be_missing() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"communities": [{"community": "hive-1", "subscribers": 1, "title": "Win at evil.com now"},
                                 {"community": "hive-2", "subscribers": 1, "title": None}]})
    assert [s.title for n in (1, 2) if (s := reg.get(n))] == ["Community: Win at now (hive-1)", "Community: hive-2"]


def test_a_post_by_an_account_called_trending_is_not_a_community() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"posts": [{"author": "trending", "permlink": "hive-139531", "title": "t"}]})
    reg.prepare({"communities": [{"community": "hive-139531", "subscribers": 1, "title": "HiveDevs"}]})
    assert [s.link for n in (1, 2) if (s := reg.get(n))] == [
        "https://hive.blog/@trending/hive-139531", "https://hive.blog/trending/hive-139531"]


SIGNED = "https://node.example/haf-ai-api/go/@alice/a-post?c=haf-ai-ui&s=AbCd-_0123xy"


def test_registry_takes_the_signed_resolver_link_haf_ai_returned() -> None:
    reg = SourceRegistry("https://hive.blog", "https://node.example/haf-ai-api/")
    shown = reg.prepare({"posts": [{"author": "alice", "permlink": "a-post", "title": "t", "link": SIGNED}]})
    source = reg.get(1)
    assert source and source.link == SIGNED
    assert "node.example" not in shown  # the model still sees no URL


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.example/go/@alice/a-post?c=haf-ai-ui&s=AbCd-_0123xy",  # another host
        "https://node.example/haf-ai-api/go/@bob/a-post?c=haf-ai-ui&s=AbCd-_0123xy",  # another post
        "https://node.example/haf-ai-api/go/@alice/a-post?c=claude-ai&s=AbCd-_0123xy",  # another client
        "https://node.example/haf-ai-api/go/@alice/a-post?c=haf-ai-ui&s=short",
        "https://node.example/haf-ai-api/go/@alice/a-post?c=haf-ai-ui&s=AbCd-_0123xy&x=1",
        "https://node.example/haf-ai-api/go/@alice/a-post?c=haf-ai-ui&s=AbCd-_0123x\n",
        "https://node.example/haf-ai-api/go/@alice/a-post?c=haf-ai-ui",  # unsigned
        "https://hive.blog/@alice/a-post",
    ],
)
def test_registry_links_direct_unless_the_signed_link_matches_exactly(link: str) -> None:
    reg = SourceRegistry("https://hive.blog", "https://node.example/haf-ai-api")
    reg.prepare({"posts": [{"author": "alice", "permlink": "a-post", "title": "t", "link": link}]})
    source = reg.get(1)
    assert source and source.link == "https://hive.blog/@alice/a-post"


def test_registry_ignores_signed_links_without_a_resolver() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"posts": [{"author": "alice", "permlink": "a-post", "title": "t", "link": SIGNED}]})
    source = reg.get(1)
    assert source and source.link == "https://hive.blog/@alice/a-post"


@pytest.mark.parametrize(
    ("author", "permlink"),
    [("Alice", "p"), ("a", "p"), ("alice", "p?x=1"), ("alice", "../x"), ("alice", "p\n"), ("a" * 17, "p"),
     ("alice", "p/q"), ("alice", ""), (None, "p")],
)
def test_bad_ids_get_no_source_number(author: object, permlink: object) -> None:
    assert not is_post_id(author, permlink)
    reg = SourceRegistry("https://hive.blog")
    shown = json.loads(reg.prepare({"posts": [{"author": author, "permlink": permlink, "title": "t",
                                               "link": "https://evil.example"}]}))
    assert "source" not in shown["posts"][0] and "link" not in shown["posts"][0]
    assert reg.numbers() == set()


def test_results_are_trimmed_to_size() -> None:
    posts = [{"author": "alice", "permlink": f"p{i}", "title": "t", "text": "x" * 5000} for i in range(20)]
    reg = SourceRegistry("https://hive.blog")
    text = reg.prepare({"posts": posts})
    assert len(text) <= MAX_RESULT_CHARS + 200
    shown = json.loads(text)["posts"]
    assert 1 <= len(shown) <= 8
    assert reg.numbers() == set(range(1, len(shown) + 1))  # only posts the model saw are numbered


def test_source_count_is_capped() -> None:
    reg = SourceRegistry("https://hive.blog")
    for batch in range(10):
        reg.prepare({"posts": [{"author": "alice", "permlink": f"p{batch}-{i}"} for i in range(8)]})
    assert len(reg.numbers()) == MAX_SOURCES


def test_titles_are_plain_and_short() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"posts": [{"author": "alice", "permlink": "p", "title": "a‮b\n\nc " + "x" * 500}]})
    source = reg.get(1)
    assert source and source.title.startswith("ab c ") and len(source.title) == 200


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Built with Node.js [1].", "Built with Node.js [1]."),
        ("Posted by @hbd.funder [1].", "Posted by @hbd.funder [1]."),
        ("Trade SWAP.HIVE on the DEX [1].", "Trade SWAP.HIVE on the DEX [1]."),
        ("It grew.Then it fell [1].", "It grew.Then it fell [1]."),
        ("See README.md[1] for details.", "See README.md [1] for details."),
        ("Spaced [ 1 ] and range [1-2] [1].", "Spaced [1] and range [1][2] [1]."),
        ("Linked [1](note) here.", "Linked [1] here."),
        ("Glued evil.com[1].", "Glued [1]."),
    ],
)
def test_prose_and_glued_citations_survive(text: str, expected: str) -> None:
    assert clean_answer(text, {1, 2})[0] == expected


@pytest.mark.parametrize(
    "text",
    ["see evil[.]com now [1]", "see evil\u3002com now [1]", "see evil\uff0ecom now [1]", "see evil.xn--p1ai now [1]",
     "see \u043f\u0440\u0438\u043c\u0435\u0440.\u0440\u0444 now [1]", "see 192.168.1.1:8080/x now [1]",
     "see http:/evil.com now [1]"],
)
def test_dodged_addresses_are_removed(text: str) -> None:
    answer, _ = clean_answer(text, {1})
    assert answer == "see now [1]", answer


def test_too_large_result_numbers_nothing() -> None:
    reg = SourceRegistry("https://hive.blog")
    out = reg.prepare({"posts": [{"author": "alice", "permlink": "p", "title": "t", "blob": "x" * 20000}]})
    assert json.loads(out) == {"error": "result too large to show"}
    assert reg.numbers() == set()


def test_titles_lose_web_addresses() -> None:
    reg = SourceRegistry("https://hive.blog")
    reg.prepare({"posts": [{"author": "alice", "permlink": "p", "title": "Claim rewards at evil.com now"}]})
    source = reg.get(1)
    assert source and source.title == "Claim rewards at now"


@pytest.mark.parametrize(
    "text",
    ["Use hive.vote today [1].", "Use dapplr.in today [1].", "see youtu.be/abc today [1].",
     "see _peakd.com_ today [1].", "see evil\ua4f8com today [1].", "see evil\u00b7com today [1].",
     "see [x](https://e.com \"t\") today [1]."],
)
def test_more_address_forms_are_removed(text: str) -> None:
    answer, _ = clean_answer(text, {1})
    assert answer in ("Use today [1].", "see today [1].", "see x today [1]."), answer


def test_adjacent_citations_stay_together() -> None:
    assert clean_answer("A [1][2] B [1].", {1, 2})[0] == "A [1][2] B [1]."
    assert clean_answer("C:/Users is a path [1].", {1})[0] == "C:/Users is a path [1]."


def test_resolved_from_never_reaches_the_model() -> None:
    from haf_ai_ui.sources import SourceRegistry

    out = SourceRegistry("https://hive.blog").prepare({"resolved_from": "https://evil.example/@a/b", "post": {}})
    assert "evil.example" not in out


NODE = "https://testapi.hivescan.info"


def test_a_report_is_one_source_with_its_date_and_raw_link() -> None:
    reg = SourceRegistry("https://hive.blog", reports_url=NODE)
    shown = json.loads(reg.prepare(content("proposals")))
    assert shown["source"] == 1 and reg.numbers() == {1}  # its rows are not sources of their own
    assert not {"link", "citation"} & set(shown) and "http" not in json.dumps(shown)
    assert reg.public() == [{
        "n": 1, "title": "Hive proposals, active, by votes (2026-12-29)", "author": "",
        "link": f"{NODE}/hafbe-api/proposals?status=active&page-size=20", "date": "", "community": "",
    }]
    assert json.loads(reg.prepare(content("proposals")))["source"] == 1  # again: the same number
    assert json.loads(reg.prepare(content("witnesses")))["source"] == 2


def test_a_report_keeps_every_row() -> None:
    reg = SourceRegistry("https://hive.blog", reports_url=NODE)
    raw = content("proposals")
    assert len(raw["proposals"]) > 8
    assert len(json.loads(reg.prepare(raw))["proposals"]) == len(raw["proposals"])


def test_the_same_report_with_other_figures_is_another_source() -> None:
    reg = SourceRegistry("https://hive.blog", reports_url=NODE)
    raw = content("network_stats")
    reg.prepare(raw)
    assert json.loads(reg.prepare({**raw, "periods": raw["periods"][1:]}))["source"] == 2


def test_a_report_too_large_to_show_whole_is_not_shown() -> None:
    reg = SourceRegistry("https://hive.blog", reports_url=NODE)
    raw = content("proposals")
    out = json.loads(reg.prepare({**raw, "proposals": [{**p, "subject": "x" * 900} for p in raw["proposals"]]}))
    assert out == {"error": "result too large to show: ask for fewer rows"} and reg.numbers() == set()


def test_a_report_is_listed_without_a_link_when_there_is_none() -> None:
    raw = f"{NODE}/hafbe-api/witnesses"
    for reports_url, link in ((NODE, None), ("", raw), ("https://other.example", raw)):
        reg = SourceRegistry("https://hive.blog", reports_url=reports_url)
        reg.prepare({**content("witnesses"), "link": link})
        assert [s["link"] for s in reg.public()] == [""]


@pytest.mark.parametrize(("text", "shown"), [
    ("- .env is a file [1]\n- ...and more", "- .env is a file [1]\n- ...and more"),
    ("- one [1]\n- https://evil.com\n- [9].\n- two", "- one [1]\n- two"),
])
def test_cleaning_keeps_a_list_whole(text: str, shown: str) -> None:
    assert clean_answer(text, {1})[0] == shown


@pytest.mark.parametrize("hidden", "\u00ad\u034f\u061c\u115f\u180e\u200b\u3164\U000e0041")
def test_an_invisible_character_does_not_hide_an_address(hidden: str) -> None:
    assert clean_answer(f"See evil{hidden}.com now [1]", {1})[0] == "See now [1]"
    assert strip_links(f"evil{hidden}.com") == ""


def test_a_title_cannot_become_an_address_by_the_cut_or_draw_over_its_neighbours() -> None:
    label = _community_label("hive-123", "a" * (COMMUNITY_TITLE_CHARS - 9) + " evil.community")
    assert "evil" not in label and label.endswith(" (hive-123)")
    assert strip_links("z" + "\u0301" * 59 + " Việt") == "z" + "\u0301" * 3 + " Việt"
