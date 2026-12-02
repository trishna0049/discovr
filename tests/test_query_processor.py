"""End-to-end query processing with a fixture vocabulary (no data files needed)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

from src.query import QueryProcessor, StructuredQuery, process_query
from src.query.schema import ProcessingMetadata
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary


@pytest.fixture
def processor(config: AppConfig) -> QueryProcessor:
    return QueryProcessor(config.query, fixture_vocabulary())


def test_readme_example(processor: QueryProcessor) -> None:
    r = processor.process("Apple iPhone 16 black 256GB under ₹80,000", "us")
    assert r.original_query == "Apple iPhone 16 black 256GB under ₹80,000"
    assert r.normalised_query == "apple iphone 16 black 256gb under ₹80,000"
    assert r.retrieval_query == "apple iphone 16 black 256gb"
    assert r.corrected_query_variant is None  # no correction qualified
    assert r.brand == "Apple"
    assert r.attribute_values("model_identifier") == ["iphone 16"]
    assert r.attribute_values("colour") == ["black"]
    assert r.attribute_values("storage") == ["256gb"]
    assert (r.max_price, r.currency, r.price_operator) == (80000.0, "INR", "<")
    assert r.filters["brand"] == ["Apple"]
    assert "category" not in r.filters
    assert r.filters["price"] == {"min": None, "max": 80000.0, "currency": "INR", "operator": "<"}


@pytest.mark.parametrize("query", ["", "   ", "\t"])
def test_empty_queries(processor: QueryProcessor, query: str) -> None:
    r = processor.process(query, "us")
    assert r.original_query == query
    assert r.normalised_query == r.retrieval_query == ""
    assert r.brand is None and r.attributes == [] and r.query_tokens == []
    assert set(r.processing_metadata.skipped.values()) == {"empty_query"}


def test_original_query_is_never_modified(processor: QueryProcessor) -> None:
    raw = "  Bluetoth SPEAKER &amp; ｆｉｔｂｉｔ  "
    r = processor.process(raw, "us")
    assert r.original_query == raw
    assert r.normalised_query == "bluetoth speaker & fitbit"
    assert r.retrieval_query == "bluetoth speaker & fitbit"  # primary: never corrected
    assert r.corrected_query_variant == "bluetooth speaker & fitbit"
    assert [(c.original, c.corrected) for c in r.corrected_terms] == [("bluetoth", "bluetooth")]


def test_primary_interpretation_uses_the_uncorrected_query(processor: QueryProcessor) -> None:
    r = processor.process("samsnug galaxy s25", "us")
    assert r.brand is None  # "samsnug" is not a brand; the corrected spelling is only a variant
    assert r.corrected_query_variant == "samsung galaxy s25"
    assert r.attribute_values("model_identifier") == ["galaxy s25"]


def test_spanish_query(processor: QueryProcessor) -> None:
    r = processor.process("Zapatillas Nike negras menos de 50€", "es")
    assert r.language == "es"
    assert r.corrected_terms == []
    assert r.processing_metadata.skipped["typo"] == "disabled_for_locale"
    assert r.brand == "NIKE"
    assert r.attribute_values("colour") == ["negras"]
    assert (r.max_price, r.currency) == (50.0, "EUR")
    assert r.category is None and r.processing_metadata.skipped["category"] == "disabled_for_locale"


def test_japanese_query(processor: QueryProcessor) -> None:
    r = processor.process("ﾊﾟﾅｿﾆｯｸ ドライヤー 5000円以下", "jp")
    assert r.normalised_query == "パナソニック ドライヤー 5000円以下"
    assert r.language == "ja" and r.processing_metadata.language_confident
    assert r.brand == "パナソニック(Panasonic)"
    assert (r.max_price, r.currency, r.price_operator) == (5000.0, "JPY", "<=")
    assert r.retrieval_query == "パナソニック ドライヤー"
    assert r.query_tokens == ["パナソニック", "ドライヤー", "5000", "円以下"]


def test_english_typo_correction_not_applied_to_spanish_or_japanese(
    processor: QueryProcessor,
) -> None:
    assert processor.process("bluetoth altavoz", "es").corrected_terms == []
    assert processor.process("bluetoth スピーカー", "jp").corrected_terms == []


def test_unknown_locale_avoids_risky_transformations(processor: QueryProcessor) -> None:
    r = processor.process("bluetoth samsung", "fr")
    assert "unknown_locale:fr" in r.processing_metadata.warnings
    assert r.locale is None and r.language == "und"
    assert r.corrected_terms == [] and r.brands == []
    assert r.processing_metadata.skipped["typo"] == "unknown_locale"


def test_category_and_compatibility_brand(processor: QueryProcessor) -> None:
    r = processor.process("otterbox case for samsung", "us")
    assert r.brand == "OtterBox"
    assert r.filters["compatible_with"] == ["SAMSUNG"]
    assert r.category == "Cases" and r.category_phrase == "case"


def test_category_is_a_soft_hint_not_a_filter(processor: QueryProcessor) -> None:
    r = processor.process("dell laptop black 16gb ram", "us")
    assert r.category == "Laptops"
    assert "category" not in r.filters
    hint = r.hints["category"]
    assert hint["name"] == "Laptops" and hint["use"] == "soft_ranking_signal"
    assert hint["evidence"] == "single_word_head" and hint["confidence"] == 0.7


def test_category_false_positive_inside_product_phrase(processor: QueryProcessor) -> None:
    r = processor.process("memory foam pillow", "us")
    assert r.category is None and r.hints == {}
    assert [m.evidence for m in r.categories] == ["single_word_head_modifier"]


@pytest.mark.parametrize(
    ("query", "colours"),
    [
        ("black panther figure", []),
        ("white noise machine", []),
        ("white noise", []),
        ("blue yeti microphone", []),
        ("black panther costume black", ["black"]),
        ("black iphone case", ["black"]),
        ("red wing boots", []),  # colour word inside a catalogue brand
    ],
)
def test_colour_words_in_names_are_not_colours(
    processor: QueryProcessor, query: str, colours: list[str]
) -> None:
    r = processor.process(query, "us")
    assert r.attribute_values("colour") == colours
    if query == "red wing boots":
        assert r.brand == "Red Wing"
        assert "attribute:colour_in_brand:red" in r.processing_metadata.warnings


def test_japanese_compound_with_brand_prefix_is_not_split(processor: QueryProcessor) -> None:
    # Documented limitation: no word segmentation inside kana runs.
    assert processor.process("ソニーテレビ", "jp").brand is None
    assert processor.process("ソニー テレビ", "jp").brand == "ソニー(SONY)"


def test_missing_category_information(processor: QueryProcessor) -> None:
    r = processor.process("running shoes", "us")
    assert r.category is None and r.category_path is None and r.categories == []


@pytest.mark.parametrize(
    ("component", "field"),
    [
        ("typo", "corrected_terms"),
        ("brand", "brands"),
        ("category", "categories"),
        ("price", "price_operator"),
        ("attributes", "attributes"),
    ],
)
def test_components_can_be_disabled(config: AppConfig, component: str, field: str) -> None:
    section = getattr(config.query, component)
    query_cfg = replace(config.query, **{component: replace(section, enabled=False)})
    r = QueryProcessor(query_cfg, fixture_vocabulary()).process(
        "bluetoth apple laptop black 256gb under $500", "us"
    )
    assert not getattr(r, field)
    assert r.processing_metadata.skipped[component] == "disabled"


def test_retrieval_query_options(config: AppConfig) -> None:
    query_cfg = replace(
        config.query,
        remove_price_from_retrieval_query=False,
        build_corrected_variant=False,
    )
    r = QueryProcessor(query_cfg, fixture_vocabulary()).process("bluetoth speaker under $50", "us")
    assert r.retrieval_query == "bluetoth speaker under $50"
    assert r.corrected_query_variant is None
    assert r.corrected_terms and r.processing_metadata.typo_proposals  # still recorded


def test_empty_vocabulary_degrades_gracefully(config: AppConfig) -> None:
    r = QueryProcessor(config.query).process("apple laptop under $500", "us")
    assert r.brand is None and r.category is None
    assert r.processing_metadata.skipped["brand"] == "no_vocabulary_for_locale"
    assert r.max_price == 500.0


def test_output_is_deterministic_and_serialisable(processor: QueryProcessor) -> None:
    a = processor.process("dell laptop 16gb ram 512gb ssd between $500 and $900", "us")
    b = processor.process("dell laptop 16gb ram 512gb ssd between $500 and $900", "us")
    assert a == b
    data = json.loads(a.model_dump_json())
    assert StructuredQuery.model_validate(data) == a


def test_schema_validation() -> None:
    meta = ProcessingMetadata(language_source="locale", language_confident=True)
    base = {
        "original_query": "x",
        "normalised_query": "x",
        "retrieval_query": "x",
        "language": "en",
        "processing_metadata": meta,
    }
    StructuredQuery(**base)
    with pytest.raises(ValidationError):
        StructuredQuery(**base, unexpected_field=1)
    with pytest.raises(ValidationError):
        StructuredQuery(**base, min_price=10, max_price=5, price_operator="between")
    with pytest.raises(ValidationError):
        StructuredQuery(**base, max_price=5)  # bound without operator


def test_non_string_query_raises(processor: QueryProcessor) -> None:
    with pytest.raises(TypeError):
        processor.process(None, "us")  # type: ignore[arg-type]


def test_process_query_accepts_an_explicit_processor(processor: QueryProcessor) -> None:
    assert process_query("hp laptop", "us", processor=processor).brand == "HP"
