"""List prices, so the service can count what each question costs and stop at the daily cap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float  # five-minute cache writes: 1.25 x input


# Anthropic list prices, checked 2026-12-21. Claude Haiku 5.5 costs more above 100K input tokens
# per request; one call here stays far below that (tool results are trimmed to 12,000 characters).
PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, 0.20, 10.0),
    "claude-mythos-5-2": Price(8.0, 40.0, 0.20, 10.0),
    "claude-fable-5-1": Price(10.0, 50.0, 1.0, 12.5),
    "claude-mythos-5-1": Price(10.0, 50.0, 1.0, 12.5),
    "claude-fable-5": Price(10.0, 50.0, 1.0, 12.5),
    "claude-opus-5-5": Price(4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": Price(5.0, 25.0, 0.50, 6.25),
    "claude-opus-4-8": Price(5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-5-5": Price(2.0, 10.0, 0.10, 2.5),
    "claude-sonnet-5": Price(2.0, 10.0, 0.20, 2.5),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),
    "fake": Price(0.0, 0.0, 0.0, 0.0),
}

# An unknown model is charged as the most expensive known one: the cap errs towards stopping early.
MOST_EXPENSIVE = max(PRICES.values(), key=lambda p: p.output)

# Models that accept the server-side refusal fallback (fallbacks="default"). Claude Haiku 5.5 has none.
FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)


def price_for(model: str) -> Price:
    return PRICES.get(model, MOST_EXPENSIVE)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def cost_usd(usage: Usage, model: str) -> float:
    """What one attempt cost at its model's price."""
    price = price_for(model)
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000
