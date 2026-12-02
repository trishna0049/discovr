"""Price conversion and invalid-value handling."""

from __future__ import annotations

import math

import pytest

from src.data.prices import PriceStatus, parse_price


@pytest.mark.parametrize(
    ("raw", "value", "status"),
    [
        ("19.99", 19.99, PriceStatus.VALID),
        ("$1,299.00", 1299.0, PriceStatus.VALID),
        ("  7 ", 7.0, PriceStatus.VALID),
        ("44630", 44630.0, PriceStatus.VALID),
        ("None", None, PriceStatus.MISSING),
        ("null", None, PriceStatus.MISSING),
        ("", None, PriceStatus.MISSING),
        (None, None, PriceStatus.MISSING),
        (math.nan, None, PriceStatus.MISSING),
        ("—", None, PriceStatus.PLACEHOLDER),
        ("from 19.95", None, PriceStatus.LOWER_BOUND_ONLY),
        ("from $1,019.95", None, PriceStatus.LOWER_BOUND_ONLY),
        ("0", None, PriceStatus.NON_POSITIVE),
        ("0.00", None, PriceStatus.NON_POSITIVE),
        ("$10.99 - $20.99", None, PriceStatus.UNPARSEABLE),
        ("ten dollars", None, PriceStatus.UNPARSEABLE),
        ("-5", None, PriceStatus.UNPARSEABLE),
        ("1,23.4", None, PriceStatus.UNPARSEABLE),
    ],
)
def test_parse_price(raw: object, value: float | None, status: PriceStatus) -> None:
    assert parse_price(raw) == (value, status)


def test_only_valid_status_carries_a_value() -> None:
    for raw in ["12.5", "None", "—", "from 3", "0", "abc"]:
        value, status = parse_price(raw)
        assert (value is not None) == (status is PriceStatus.VALID)
        if value is not None:
            assert value > 0
