"""Price parsing for the Amazon Reviews 2023 metadata ``price`` column.

The raw column is a string. Observed formats (Phase 1 profiling, all 10 shards):
plain decimals such as ``"19.99"``; the literal string ``"None"`` for missing
prices; ``"—"`` as a placeholder; and ``"from 19.95"`` giving only a lower bound.

Invalid or non-exact prices become ``None`` with an explicit status — no value
is ever imputed. The raw string is preserved separately by the pipeline.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from src.data.text import is_missing


class PriceStatus(StrEnum):
    """Outcome of parsing one raw price value."""

    VALID = "valid"
    MISSING = "missing"  # null, empty, or the literal string "None"/"null"/"nan"
    PLACEHOLDER = "placeholder"  # dash-like placeholders such as "—"
    LOWER_BOUND_ONLY = "lower_bound_only"  # e.g. "from 19.95": not an exact price
    NON_POSITIVE = "non_positive"  # parsed, but <= 0
    UNPARSEABLE = "unparseable"


_MISSING_TOKENS = frozenset({"", "none", "null", "nan", "n/a", "na"})
_PLACEHOLDER_TOKENS = frozenset({"\u2014", "\u2013", "-", "--", "?"})  # em dash, en dash
_NUMBER_RE = re.compile(r"^\$?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)$")
_LOWER_BOUND_RE = re.compile(r"^from\s+\$?\s*[\d,]+(?:\.\d+)?$", re.IGNORECASE)


def parse_price(raw: Any) -> tuple[float | None, PriceStatus]:
    """Parse a raw price string into ``(value, status)``.

    ``value`` is a positive float only when ``status`` is :attr:`PriceStatus.VALID`.
    """
    if is_missing(raw):
        return None, PriceStatus.MISSING
    text = str(raw).strip()
    lowered = text.casefold()
    if lowered in _MISSING_TOKENS:
        return None, PriceStatus.MISSING
    if text in _PLACEHOLDER_TOKENS:
        return None, PriceStatus.PLACEHOLDER
    if _LOWER_BOUND_RE.match(text):
        return None, PriceStatus.LOWER_BOUND_ONLY
    match = _NUMBER_RE.match(text)
    if not match:
        return None, PriceStatus.UNPARSEABLE
    value = float(match.group(1).replace(",", ""))
    if value <= 0:
        return None, PriceStatus.NON_POSITIVE
    return value, PriceStatus.VALID
