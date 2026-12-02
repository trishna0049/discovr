"""Price-intent extraction."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.query.evaluation_cases import PRICE_CASES
from src.query.normalize import normalise_query
from src.query.price import PriceExtractor, parse_number
from src.query.schema import PriceIntent
from src.utils.config import AppConfig

LANG = {"us": "en", "es": "es", "jp": "ja"}


@pytest.fixture
def extractor(config: AppConfig) -> PriceExtractor:
    return PriceExtractor(config.query.price)


@pytest.mark.parametrize("case", PRICE_CASES, ids=lambda c: c.query)
def test_controlled_price_cases(extractor: PriceExtractor, case) -> None:
    result = extractor.extract(normalise_query(case.query), LANG[case.locale])
    if case.expected is None:
        assert result.intent is None, result.intent
        return
    lo, hi, currency, operator = case.expected
    intent = result.intent
    assert intent is not None, result.notes
    assert intent.min_price == (None if lo is None else pytest.approx(lo))
    assert intent.max_price == (None if hi is None else pytest.approx(hi))
    assert (intent.currency, intent.price_operator) == (currency, operator)


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("20000", "en", 20000.0),
        ("20,000", "en", 20000.0),
        ("1,00,000", "en", 100000.0),
        ("19.99", "en", 19.99),
        ("1,234.56", "en", 1234.56),
        ("1.000", "es", 1000.0),
        ("19,99", "es", 19.99),
        ("1.234,56", "es", 1234.56),
        ("19,99", "en", None),  # ambiguous outside Spanish
        ("1,2,3", "en", None),
    ],
)
def test_parse_number(text: str, language: str, expected: float | None) -> None:
    assert parse_number(text, language) == expected


def test_raw_expression_is_preserved(extractor: PriceExtractor) -> None:
    result = extractor.extract("phone below ₹20,000 black", "en")
    assert result.intent is not None
    assert result.intent.raw_price_expression == "below ₹20,000"
    assert result.span is not None


def test_currency_is_never_assumed(extractor: PriceExtractor) -> None:
    for text, language in [("laptop under 20000", "en"), ("reloj hasta 50", "es")]:
        intent = extractor.extract(text, language).intent
        assert intent is not None and intent.currency is None


@pytest.mark.parametrize(
    ("text", "note_prefix"),
    [
        ("between 900 and 500 dollars", "rejected:invalid_range"),
        ("between $10 and €20", "rejected:conflicting_currencies"),
        ("multivitamin for men over 50", "rejected:age_context"),
        ("laptop under 5 lbs", "rejected:quantity_unit"),
        ("air max 90", "rejected:weak_operator_without_currency"),
        ("$25 gift card", "amount_without_operator"),
    ],
)
def test_rejections_are_explained(extractor: PriceExtractor, text: str, note_prefix: str) -> None:
    result = extractor.extract(text, "en")
    assert result.intent is None
    assert any(n.startswith(note_prefix) for n in result.notes), result.notes


def test_conflicting_multiple_expressions_are_ambiguous(extractor: PriceExtractor) -> None:
    result = extractor.extract("under 100 under 200", "en")
    assert result.intent is None
    assert "ambiguous:multiple_price_expressions" in result.notes


def test_price_intent_schema_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        PriceIntent(min_price=10, max_price=5, price_operator="between", raw_price_expression="x")
    with pytest.raises(ValidationError):
        PriceIntent(price_operator="<", raw_price_expression="x")  # no bound at all
    with pytest.raises(ValidationError):
        PriceIntent(max_price=-1, price_operator="<", raw_price_expression="x")
