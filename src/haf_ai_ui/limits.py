"""Per-visitor limits: a few questions per 10 minutes, a daily total, one question at a time."""

from __future__ import annotations

import calendar
import ipaddress
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .config import IPNetwork
from .spend import utc_day

WINDOW_S = 600


@dataclass(frozen=True)
class Refusal:
    code: str  # "one_at_a_time" | "per_10min" | "per_day"
    message: str
    retry_after_s: int


@dataclass
class _Visitor:
    recent: deque[float] = field(default_factory=deque)
    refunded: deque[float] = field(default_factory=deque)
    day: str = ""
    day_count: int = 0
    day_spent: float = 0.0
    busy: bool = False


def _seconds_to_utc_midnight(now: float) -> int:
    t = time.gmtime(now)
    midnight = calendar.timegm((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0)) + 86400
    return max(1, int(midnight - now))


class VisitorLimits:
    def __init__(
        self,
        per_window: int,
        per_day: int,
        *,
        max_visitors: int = 50_000,
        clock: Callable[[], float] = time.time,
    ):
        self.per_window = per_window
        self.per_day = per_day
        self._max_visitors = max_visitors
        self._clock = clock
        self._visitors: OrderedDict[str, _Visitor] = OrderedDict()

    def acquire(self, key: str) -> Refusal | None:
        """Count a question for this visitor, or say why it is refused. Pair with release()."""
        now = self._clock()
        visitor = self._visitors.get(key)
        if visitor is None:
            self._evict()
            visitor = _Visitor()
            self._visitors[key] = visitor
        self._visitors.move_to_end(key)
        if visitor.busy:
            return Refusal("one_at_a_time", "Please wait for your current question to finish.", 5)
        while visitor.recent and visitor.recent[0] <= now - WINDOW_S:
            visitor.recent.popleft()
        today = utc_day(now)
        if visitor.day != today:
            visitor.day, visitor.day_count, visitor.day_spent = today, 0, 0.0
        if visitor.day_count >= self.per_day:
            return Refusal("per_day", f"You have asked {self.per_day} questions today.", _seconds_to_utc_midnight(now))
        if len(visitor.recent) >= self.per_window:
            wait = int(visitor.recent[0] + WINDOW_S - now) + 1
            return Refusal("per_10min", f"You can ask {self.per_window} questions per 10 minutes.", max(1, wait))
        visitor.recent.append(now)
        visitor.day_count += 1
        visitor.busy = True
        return None

    def left(self, key: str) -> int:
        """How many questions this visitor could ask now. Counts nothing and remembers no one."""
        visitor = self._visitors.get(key)
        if visitor is None:
            return min(self.per_window, self.per_day)
        now = self._clock()
        recent = sum(1 for t in visitor.recent if t > now - WINDOW_S)
        today = visitor.day_count if visitor.day == utc_day(now) else 0
        return max(0, min(self.per_window - recent, self.per_day - today))

    def spent_today(self, key: str) -> float:
        visitor = self._visitors.get(key)
        return visitor.day_spent if visitor is not None and visitor.day == utc_day(self._clock()) else 0.0

    def charge(self, key: str, cost: float) -> None:
        """Add a question's cost to the visitor's day (counted against their share of the cap)."""
        visitor = self._visitors.get(key)
        if visitor is not None:
            visitor.day_spent += max(0.0, cost)

    def release(self, key: str, refund: bool = False) -> None:
        """The question is finished. refund: do not count it (it failed on our side, at no cost).
        Only so many per 10 minutes: retries while a source is down must meet a limit too."""
        visitor = self._visitors.get(key)
        if visitor is not None:
            visitor.busy = False
            now = self._clock()
            while visitor.refunded and visitor.refunded[0] <= now - WINDOW_S:
                visitor.refunded.popleft()
            if refund and len(visitor.refunded) < self.per_window:
                visitor.refunded.append(now)
                visitor.recent.pop()  # one question at a time: the last one counted is this one
                visitor.day_count -= 1

    def _evict(self) -> None:
        # Make room for one more by forgetting the least recently seen visitors not mid-question.
        while len(self._visitors) >= self._max_visitors:
            for key, visitor in self._visitors.items():
                if not visitor.busy:
                    del self._visitors[key]
                    break
            else:
                return


def visitor_address(
    peer: str | None, real_ips: Sequence[str], trusted: Sequence[IPNetwork]
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The visitor's address: X-Real-IP only from a trusted proxy, and only if sent exactly once.
    None when it is not a valid address."""
    try:
        ip = ipaddress.ip_address(peer or "")
        if len(real_ips) == 1 and any(ip in net for net in trusted):
            ip = ipaddress.ip_address(real_ips[0].strip())
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def forwarded_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """What HAF AI is told of a visitor: an IPv6 visitor's /64 only, the most it tells apart
    (the rest of the address can be stable or hardware-derived; a zone id, "fe80::1%eth0", whose
    text after the % may be anything, goes too)."""
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network((ip, 64), strict=False).network_address)
    return str(ip)


class CallBudget:
    """Ask Hive's cap on HAF AI tool calls, all visitors together. Without forwarding, HAF AI
    limits Ask Hive as one client; with each visitor's address forwarded, this keeps someone
    with many addresses from spending HAF AI's shared capacity through Ask Hive."""

    def __init__(self, calls_per_min: int, searches_per_min: int, clock: Callable[[], float] = time.monotonic):
        self._max_calls, self._max_searches = calls_per_min, searches_per_min
        self._clock = clock
        self._calls: deque[float] = deque()
        self._searches: deque[float] = deque()

    def take(self, search: bool) -> bool:
        now = self._clock()
        for times in (self._calls, self._searches):
            while times and now - times[0] >= 60:
                times.popleft()
        if len(self._calls) >= self._max_calls or (search and len(self._searches) >= self._max_searches):
            return False
        self._calls.append(now)
        if search:
            self._searches.append(now)
        return True


def visitor_key(peer: str | None, real_ips: Sequence[str], trusted: Sequence[IPNetwork]) -> str:
    """The visitor_address, with IPv6 visitors grouped by /56, the block a home subscriber
    commonly holds, so rotating through addresses (or /64s) in it does not buy more questions.
    """
    ip = visitor_address(peer, real_ips, trusted)
    if ip is None:
        return "unknown"
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network((ip, 56), strict=False))
    return str(ip)
