"""Standard OpenAI API cost accounting for the GPT navigation backend."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any


PRICING_SNAPSHOT_DATE = "2026-11-03"
SHORT_CONTEXT_LIMIT_TOKENS = 272_000
_MILLION = Decimal(1_000_000)

# Standard-speed GPT-6 Astra prices per million tokens as of the snapshot date.
_ASTRA_RATES = {
    "short": {
        "ordinary_input": Decimal("10"),
        "cached_input": Decimal("1"),
        "cache_write": Decimal("12.5"),
        "output": Decimal("50"),
    },
    "long": {
        "ordinary_input": Decimal("20"),
        "cached_input": Decimal("2"),
        "cache_write": Decimal("25"),
        "output": Decimal("75"),
    },
}
_TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
)


def _token_count(usage: Mapping[str, Any], name: str) -> int:
    value = usage.get(name, 0)
    if value is None:
        return 0
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


def estimate_standard_api_cost(model: str, usage: Mapping[str, Any]) -> dict[str, Any]:
    """Calculate a GPT-6 Astra Standard API-equivalent cost from one SDK usage record."""
    if model != "gpt-6-astra":
        raise ValueError(f"No fixed API rate card is defined for {model!r}")

    tokens = {name: _token_count(usage, name) for name in _TOKEN_FIELDS}
    ordinary_input_tokens = (
        tokens["input_tokens"]
        - tokens["cached_input_tokens"]
        - tokens["cache_write_input_tokens"]
    )
    if ordinary_input_tokens < 0:
        raise ValueError("input token categories exceed input_tokens")

    tier = "long" if tokens["input_tokens"] > SHORT_CONTEXT_LIMIT_TOKENS else "short"
    rates = _ASTRA_RATES[tier]
    component_costs = {
        "ordinary_input_usd": Decimal(ordinary_input_tokens) * rates["ordinary_input"] / _MILLION,
        "cached_input_usd": Decimal(tokens["cached_input_tokens"]) * rates["cached_input"] / _MILLION,
        "cache_write_usd": Decimal(tokens["cache_write_input_tokens"]) * rates["cache_write"] / _MILLION,
        # output_tokens already includes reasoning tokens in API billing.
        "output_usd": Decimal(tokens["output_tokens"]) * rates["output"] / _MILLION,
    }
    total = sum(component_costs.values(), start=Decimal())
    return {
        "model": model,
        "currency": "USD",
        "pricing_basis": "OpenAI API standard speed",
        "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
        "context_tier": tier,
        "cache_write_ttl": "30m_default",
        "token_usage": {**tokens, "ordinary_input_tokens": ordinary_input_tokens},
        "rates_usd_per_million_tokens": {name: float(rate) for name, rate in rates.items()},
        "components_usd": {name: float(cost) for name, cost in component_costs.items()},
        "cost_usd": float(total),
        "cost_usd_exact": format(total, "f"),
    }


def aggregate_standard_api_costs(costs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate complete per-request Standard API-equivalent estimates."""
    entries = list(costs)
    if not entries:
        return {
            "currency": "USD",
            "pricing_basis": "OpenAI API standard speed",
            "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
            "request_count": 0,
            "cost_usd": 0.0,
            "cost_usd_exact": "0",
            "components_usd": {},
            "token_usage": {},
        }

    token_usage: dict[str, int] = {}
    components: dict[str, Decimal] = {}
    total = Decimal()
    for entry in entries:
        if entry.get("model") != "gpt-6-astra":
            raise ValueError("Cannot aggregate mixed or unsupported model rate cards")
        for name, value in entry["token_usage"].items():
            token_usage[name] = token_usage.get(name, 0) + int(value)
        for name, value in entry["components_usd"].items():
            components[name] = components.get(name, Decimal()) + Decimal(str(value))
        total += Decimal(str(entry["cost_usd_exact"]))

    return {
        "model": "gpt-6-astra",
        "currency": "USD",
        "pricing_basis": "OpenAI API standard speed",
        "pricing_snapshot_date": PRICING_SNAPSHOT_DATE,
        "cache_write_ttl": "30m_default",
        "request_count": len(entries),
        "token_usage": token_usage,
        "components_usd": {name: float(value) for name, value in components.items()},
        "cost_usd": float(total),
        "cost_usd_exact": format(total, "f"),
    }
