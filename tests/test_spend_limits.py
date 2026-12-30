"""The daily cap and the per-visitor limits."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path

import pytest
from conftest import FakeHafAi, ScriptedModel, make_asker, text_turn, tool_turn

from haf_ai_ui.limits import CallBudget, VisitorLimits, visitor_key
from haf_ai_ui.pricing import MOST_EXPENSIVE, PRICES, Usage, cost_usd, price_for
from haf_ai_ui.spend import SpendLedger

DAY = 1_766_361_600.0  # 2025-12-22 00:00:00 UTC


class Clock:
    def __init__(self, t: float = DAY + 3600):
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_reservations_keep_concurrent_calls_under_the_cap() -> None:
    ledger = SpendLedger(1.0, None, Clock())
    a = ledger.try_reserve(0.4)
    b = ledger.try_reserve(0.4)
    assert a and b
    assert ledger.try_reserve(0.4) is None
    ledger.settle(a, 0.1)
    assert ledger.try_reserve(0.4) is not None


def test_settle_charges_the_real_cost_even_above_the_reservation() -> None:
    ledger = SpendLedger(1.0, None, Clock())
    r = ledger.try_reserve(0.1)
    assert r
    ledger.settle(r, 0.3)
    ledger.settle(r, 0.3)  # closing twice must not free the reservation twice
    assert round(ledger.spent, 6) == 0.6
    assert round(ledger.remaining(), 6) == 0.4


def test_spending_survives_a_restart_and_resets_next_day(tmp_path: Path) -> None:
    path, clock = tmp_path / "spend.json", Clock()
    ledger = SpendLedger(1.0, path, clock)
    r = ledger.try_reserve(0.5)
    assert r
    ledger.settle(r, 0.9)
    assert round(SpendLedger(1.0, path, clock).spent, 6) == 0.9
    clock.t += 86400
    assert SpendLedger(1.0, path, clock).spent == 0.0
    assert json.loads(path.read_text())["spent_usd"] == 0.9  # file untouched until the next write


def test_day_rolls_over_in_a_running_ledger(tmp_path: Path) -> None:
    clock = Clock()
    ledger = SpendLedger(1.0, tmp_path / "s.json", clock)
    r = ledger.try_reserve(0.5)
    assert r
    ledger.settle(r, 1.0)
    assert ledger.try_reserve(0.1) is None
    clock.t += 86400
    assert ledger.try_reserve(0.1) is not None


@pytest.mark.parametrize("content", ["{not json", "[1]", '{"day": 5}', '"x"', '{"day": "2025-12-22"}'])
def test_unreadable_spending_file_closes_the_budget(tmp_path: Path, content: str) -> None:
    path = tmp_path / "spend.json"
    path.write_text(content)
    ledger = SpendLedger(2.0, path, Clock())
    assert ledger.remaining() == 0.0 or json.loads(content).get("day") != "2025-12-22"


def test_state_dir_must_be_writable(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        SpendLedger(1.0, blocker / "spend.json", Clock()).check_writable()
    SpendLedger(1.0, tmp_path / "ok" / "spend.json", Clock()).check_writable()
    assert not list((tmp_path / "ok").iterdir())  # the probe is removed


def test_visitor_spend_is_tracked_per_day() -> None:
    clock = Clock()
    limits = VisitorLimits(per_window=5, per_day=5, clock=clock)
    assert limits.acquire("v") is None
    limits.charge("v", 0.25)
    limits.charge("v", -1)
    limits.release("v")
    assert limits.spent_today("v") == 0.25 and limits.spent_today("other") == 0.0
    clock.t += 86400
    assert limits.spent_today("v") == 0.0


def test_unknown_model_is_charged_at_the_highest_price() -> None:
    assert price_for("claude-new-9") == MOST_EXPENSIVE
    assert MOST_EXPENSIVE.output >= max(p.output for p in PRICES.values())


def test_cost_counts_every_token_kind() -> None:
    usage = Usage(1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost_usd(usage, "claude-opus-5-5") == 4.0 + 20.0 + 0.20 + 5.0
    assert cost_usd(Usage(cache_write_tokens=1_000_000), "claude-haiku-5-5") == 0.125


async def test_question_stops_when_the_cap_is_reached() -> None:
    hafai = FakeHafAi()
    # Each call costs $1 of output at opus prices.
    usage = Usage(0, 50_000)
    model = ScriptedModel([tool_turn(("search_posts", {"query": "x"}), usage=usage, model="claude-opus-5-5"),
                           text_turn("A [1].", usage=usage, model="claude-opus-5-5")], model_id="claude-opus-5-5")
    asker = make_asker(model, hafai, cap=1.05)  # room for the first call's bound, not the second's
    outcome = await asker.ask("q?")
    assert outcome.status == "budget"
    assert len(model.seen) == 1
    assert not asker.can_start()


async def test_call_bound_is_an_upper_bound_including_a_dearer_fallback() -> None:
    from haf_ai_ui.ask import system_prompt

    model = ScriptedModel([], model_id="claude-opus-5-5")
    asker = make_asker(model)
    messages = [{"role": "user", "content": "é" * 1000}]
    size = len(system_prompt().encode()) + len(b"[]") + len(json.dumps(messages, ensure_ascii=False).encode())
    single = asker.call_bound([], messages)
    # Every byte at the cache-write price (the dearest input rate), plus max_tokens of output.
    assert single == pytest.approx((size * 5.0 + 2048 * 20.0) / 1e6)
    model.uses_fallbacks = True
    second = (size * MOST_EXPENSIVE.cache_write + 2048 * MOST_EXPENSIVE.output) / 1e6
    assert asker.call_bound([], messages) == pytest.approx(single + second)


@pytest.mark.parametrize(("char", "size"), [("a", 1), ("\u0436", 2), ("\u4e2d", 3), ("\U0001f600", 4), ("\ud800", 3)])
def test_the_bound_counts_the_bytes_a_text_is_sent_as(char: str, size: int) -> None:
    asker = make_asker(ScriptedModel([], model_id="claude-haiku-5-5"))
    empty, full = (asker.call_bound([], [{"role": "user", "content": text}]) for text in ("", char * 1000))
    assert full - empty == pytest.approx(1000 * size * 0.125 / 1e6)


def test_ten_minute_window_day_cap_and_one_at_a_time() -> None:
    clock = Clock()
    limits = VisitorLimits(per_window=2, per_day=3, clock=clock)
    assert limits.acquire("v") is None
    busy = limits.acquire("v")
    assert busy and busy.code == "one_at_a_time"
    limits.release("v")
    assert limits.acquire("v") is None
    limits.release("v")
    window = limits.acquire("v")
    assert window and window.code == "per_10min" and 1 <= window.retry_after_s <= 601
    clock.t += 601
    assert limits.acquire("v") is None
    limits.release("v")
    clock.t += 601
    day = limits.acquire("v")
    assert day and day.code == "per_day"
    assert day.retry_after_s == 86400 - 3600 - 1202
    assert limits.acquire("other") is None


def test_day_cap_resets_at_utc_midnight() -> None:
    clock = Clock(DAY + 86400 - 60)
    limits = VisitorLimits(per_window=10, per_day=1, clock=clock)
    assert limits.acquire("v") is None
    limits.release("v")
    assert limits.acquire("v") is not None
    clock.t += 120
    assert limits.acquire("v") is None


def test_eviction_keeps_busy_visitors() -> None:
    limits = VisitorLimits(per_window=5, per_day=5, max_visitors=2, clock=Clock())
    assert limits.acquire("a") is None  # busy
    assert limits.acquire("b") is None
    limits.release("b")
    assert limits.acquire("c") is None  # evicts b, not busy a
    refusal = limits.acquire("a")
    assert refusal and refusal.code == "one_at_a_time"


TRUSTED = (ipaddress.ip_network("10.0.0.0/8"),)


def test_visitor_key_believes_x_real_ip_only_from_a_trusted_proxy() -> None:
    assert visitor_key("10.0.0.2", ["198.51.100.7"], TRUSTED) == "198.51.100.7"
    assert visitor_key("203.0.113.5", ["198.51.100.7"], TRUSTED) == "203.0.113.5"
    assert visitor_key("10.0.0.2", ["198.51.100.7", "198.51.100.8"], TRUSTED) == "10.0.0.2"
    assert visitor_key("10.0.0.2", [], TRUSTED) == "10.0.0.2"
    assert visitor_key("10.0.0.2", ["not-an-ip"], TRUSTED) == "unknown"
    assert visitor_key(None, [], TRUSTED) == "unknown"


def test_visitor_key_groups_ipv6_by_56() -> None:
    a = visitor_key("2001:db8:1:2:aaaa::1", [], ())
    b = visitor_key("2001:db8:1:ff:bbbb::9", [], ())
    assert a == b == "2001:db8:1::/56"
    assert visitor_key("2001:db8:1:100::1", [], ()) != a
    assert visitor_key("::ffff:198.51.100.7", [], ()) == "198.51.100.7"


def test_the_call_budget_caps_calls_and_searches_per_minute() -> None:
    now = [0.0]
    budget = CallBudget(3, 1, clock=lambda: now[0])
    assert budget.take(search=True)
    assert not budget.take(search=True)  # one search a minute
    assert budget.take(search=False) and budget.take(search=False)
    assert not budget.take(search=False)  # three calls a minute
    now[0] = 59.9
    assert not budget.take(search=False)
    now[0] = 60.0
    assert budget.take(search=True)


# similar_posts counts too: HAF AI's per-client search limit counts both, so Ask Hive must
# refuse first, with its own busy answer, not pass HAF AI's rate_limited on.
@pytest.mark.parametrize(
    "second", [("search_posts", {"query": "b"}), ("similar_posts", {"author": "a", "permlink": "p"})]
)
async def test_a_spent_call_budget_tells_the_model_the_demo_is_busy(second: tuple[str, dict[str, str]]) -> None:
    hafai = FakeHafAi()
    model = ScriptedModel([tool_turn(("search_posts", {"query": "a"}), second), text_turn("done")])
    asker = make_asker(model, hafai)
    asker.call_budget = CallBudget(10, 1)
    await asker.ask("how do resource credits work")
    assert [name for name, _ in hafai.calls] == ["search_posts"]
    results = model.seen[1][-1]["content"]
    assert results[1]["is_error"] and "busy" in results[1]["content"]


def test_refunds_are_limited_per_ten_minutes() -> None:
    clock = Clock()
    limits = VisitorLimits(per_window=2, per_day=20, clock=clock)
    for _ in range(2):
        for left in (2, 2, 1, 0):
            assert limits.acquire("a") is None
            limits.release("a", refund=True)
            assert limits.left("a") == left
        assert limits.acquire("a") is not None
        clock.t += 601


def test_what_is_left_refills_and_a_refund_gives_one_back() -> None:
    clock = Clock()
    limits = VisitorLimits(per_window=2, per_day=3, clock=clock)
    assert limits.left("a") == 2
    assert limits.acquire("a") is None
    limits.release("a")
    assert limits.left("a") == 1
    assert limits.acquire("a") is None
    limits.release("a", refund=True)
    assert limits.left("a") == 1 and limits.left("b") == 2
    clock.t += 601
    assert limits.left("a") == 2  # the 10 minutes are over; one of the day's three is used
    for _ in range(2):
        assert limits.acquire("a") is None
        limits.release("a")
    clock.t += 601
    assert limits.left("a") == 0  # the day's three
    clock.t += 86400
    assert limits.left("a") == 2
