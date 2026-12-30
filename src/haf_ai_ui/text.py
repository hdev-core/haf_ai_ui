"""Turning the model's text into what the page shows.

Whatever the model writes, the page shows no link but the server-built source links: URLs,
markdown links and web addresses are removed from the answer, and a citation survives only if
it names a post the model actually retrieved. Every step here is linear in the text's length.

A bare word with a dot is removed only if it ends in a web top-level domain from a fixed list
(or an internationalised one), so ordinary prose stays: Node.js, README.md, SWAP.HIVE, version
1.28.11, and @mentions of dotted Hive accounts are kept.
"""

from __future__ import annotations

import re
import unicodedata

MAX_ANSWER_CHARS = 4000
# Bounded parts and excluded delimiters keep these linear.
_MD_LINK = re.compile(r"!?\[([^\[\]\n]{0,300})\]\(([^()\s]{0,2000})(?:\s{1,3}\"[^\"\n]{0,300}\")?\)")
_CITE = re.compile(r"\[\s{0,3}(\d{1,3}(?:\s{0,3}(?:[,;]|-|–)\s{0,3}\d{1,3}){0,9})\s{0,3}\]")
_SHOWN_CITE = re.compile(r"\[(\d{1,3})\]")
# Bold text, whose marks the page would show. Only pairs, and none opening right after an ASCII
# word ("2**3"); languages without spaces do join bold text to what follows it.
_BOLD = re.compile(r"(?<![A-Za-z0-9_)*])(\*{2,3})(?=[^\s*])([^*\n]{1,300})(?<=\S)\1(?!\*)")
# HAF AI's marks around quoted text, in case the model copies them.
_QUOTE_MARK = re.compile(r"\[/?quote\] ?", re.I)
# Control and invisible characters: one inside an address would hide it from the checks below.
_CONTROL = re.compile(
    r"[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u00ad\u034f\u061c\u115f\u1160\u180e\u200b-\u200f"
    r"\u2028-\u202e\u2060-\u206f\u3164\ufeff\U000e0000-\U000e007f]"
)
# Accents piled on one letter, which draw over the lines around it: three are kept.
_ACCENT = r"[\u0300-\u036f\u0489\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff]"
_PILED = re.compile(f"(?<={_ACCENT * 3}){_ACCENT}+")
_EMPTY_ITEM = re.compile(r"[-*•][\s.,;:!?]*")
_TOKEN = re.compile(r"\S+")
# Dots written to dodge filters: evil[.]com, evil(.)com, and look-alike dots.
_DOTS = re.compile(r"\[\.\]|\(\.\)|\{\.\}|[。．｡ꓸ‧·․﹒]")
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]{1,20}:/")
_HOST = re.compile(r"(?:[\w-]{1,63}\.){1,10}([\w-]{2,63})(?![\w-])")
_IP = re.compile(r"\A\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?:/|\Z)")
_TRAILING = ".,;:!?)]}\"'_*~`"
# Top-level domains web addresses commonly use. Deliberately absent, because they are also file
# extensions or words: md, js, py, ts, rs, go, pl, hive (see also _WORDLIKE_TLDS).
WEB_TLDS = frozenset(
    """com net org io blog app xyz co info link ly gg ai dev site online club top cc tv social
    news eu uk de fr ru cn jp br ca au nl es ch se biz pro live fun shop store cloud page tech space
    website world network finance money exchange cash crypto bet win vip icu cyou buzz click lol
    wtf ws su la pw tk ml ga cf gq ink art bio vote pizza zone fyi one wiki studio games today vc im
    be gl""".split()
)
# Endings that are also words: an address only as a whole token (dapplr.in), never inside prose.
_WORDLIKE_TLDS = frozenset("in is it us so sh me to".split())


def _is_link_token(token: str) -> bool:
    core = _DOTS.sub(".", unicodedata.normalize("NFKC", token)).strip(_TRAILING + "([{\"'<>")
    lowered = core.lower()
    if lowered.startswith(("www.", "mailto:")) or _SCHEME.search(lowered):
        return True
    if lowered.startswith("@"):  # a Hive account, e.g. @hbd.funder
        return False
    if _IP.match(lowered):
        return True
    if len(core) > 300:
        return "." in core and "/" in core
    for match in _HOST.finditer(lowered):
        tld = match.group(1)
        if tld in WEB_TLDS or tld.startswith("xn--") or (not tld.isascii() and tld.isalpha()):
            return True
        with_path = lowered[match.end() : match.end() + 1] in ("/", ":")
        whole = match.start() == 0 and match.end() == len(lowered)
        if tld.isalpha() and (with_path or (whole and tld in _WORDLIKE_TLDS)):
            # host.tld/path is an address whatever the ending (youtu.be/x, evil.games/x).
            return True
    return False


def _drop_links(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if not _is_link_token(token):
            return token
        # Keep closing punctuation so a sentence still ends.
        tail = token[len(token.rstrip(_TRAILING)) :]
        return tail if tail in (".", ",", ";", ":", "!", "?") else ""

    return _TOKEN.sub(replace, text)


def strip_links(text: str) -> str:
    """Remove web addresses from a short text (post titles shown as link labels)."""
    text = _PILED.sub("", _CONTROL.sub("", text))
    return " ".join(_drop_links(_MD_LINK.sub(lambda m: m.group(1), text)).split())


def _citation_numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group.strip()):
        bounds = [int(x) for x in re.split(r"\s*[-–]\s*", part)]
        if len(bounds) == 2 and 0 < bounds[1] - bounds[0] < 10:
            numbers.extend(range(bounds[0], bounds[1] + 1))
        else:
            numbers.extend(bounds)
    return numbers


def clean_answer(text: str, valid: set[int]) -> tuple[str, list[int]]:
    """(answer for the page, the cited sources' numbers in first-cited order). The answer's own
    citations count from 1 in that order: [2] is the second number of the list."""
    text = _CONTROL.sub("", text[: MAX_ANSWER_CHARS * 2])
    # Before the addresses go: one inside bold text would take one of its two marks along.
    text = _BOLD.sub(r"\2", text)
    text = _QUOTE_MARK.sub("", text)
    # A markdown link whose label is a citation keeps the citation: [1](note) -> [1].
    text = _MD_LINK.sub(lambda m: f"[{m.group(1)}]" if m.group(1).strip().isdigit() else m.group(1), text)
    # Detach citations from the word before them, so removing that word cannot take them along.
    text = _CITE.sub(lambda m: m.group(0) if text[m.start() - 1 : m.start()] in ("", " ", "\n", "]")
                     else f" {m.group(0)}", text)
    text = _drop_links(text)
    text = _CITE.sub(lambda m: "".join(f"[{n}]" for n in _citation_numbers(m.group(1)) if n in valid), text)
    # Tidy what the steps above left: doubled spaces, space before punctuation, empty brackets.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"(?m)(?<!^[-*•]) +([.,;:!?])", r"\1", text)  # not after a list mark: "- .env"
    text = re.sub(r"\(\s{0,3}\)", "", text)
    # A list item that was only an address or an unknown citation is empty now.
    lines = [line for line in map(str.strip, text.split("\n")) if not _EMPTY_ITEM.fullmatch(line)]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + " …"
    # Last, and in one pass: only what is still in the text is cited, and no new number is read as an old one.
    cited: dict[int, int] = {}
    text = _SHOWN_CITE.sub(
        lambda m: f"[{cited.setdefault(int(m.group(1)), len(cited) + 1)}]" if int(m.group(1)) in valid else "", text
    )
    return text, list(cited)
