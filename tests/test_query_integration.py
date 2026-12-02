"""Integration tests with the real (cached) vocabulary and processed data.

Marked ``data``: they need the Phase 1 outputs. The vocabulary is loaded from
``models/query/`` (built on first use, ~90 s). No network access.
"""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest

from src.query.evaluation_cases import BRAND_CASES, CATEGORY_CASES, TYPO_CASES
from src.query.processor import QueryProcessor
from src.query.vocabulary import brand_aliases, load_or_build_vocabulary
from src.utils.config import AppConfig

pytestmark = pytest.mark.data

_TYPO_LIMITATIONS = {"wireles mouse", "jewlery box"}  # misspellings frequent in titles
_CATEGORY_LIMITATIONS = {"nintendo switch"}  # "switch" is a real category word


@pytest.fixture(scope="module")
def real_processor() -> QueryProcessor:
    from src.utils.config import load_config

    config = load_config()
    if not config.data.outputs.esci_products.is_file():
        pytest.skip("processed outputs not available")
    return QueryProcessor(config.query, load_or_build_vocabulary(config))


def _params(cases, limitations, reason):
    for case in cases:
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if case.query in limitations else []
        yield pytest.param(case, id=case.query, marks=marks)


@pytest.mark.parametrize("case", BRAND_CASES, ids=lambda c: c.query)
def test_brand_cases(real_processor: QueryProcessor, case) -> None:
    r = real_processor.process(case.query, case.locale)
    primary = next((b for b in r.brands if b.role == "product"), None)
    if case.primary is None:
        assert primary is None, primary
    else:
        assert primary is not None and case.primary in brand_aliases(primary.brand_key)
    compat = [b for b in r.brands if b.role == "compatibility"]
    for expected in case.compatibility:
        assert any(expected in brand_aliases(b.brand_key) for b in compat)


@pytest.mark.parametrize(
    "case", list(_params(TYPO_CASES, _TYPO_LIMITATIONS, "documented limitation"))
)
def test_typo_cases(real_processor: QueryProcessor, case) -> None:
    r = real_processor.process(case.query, case.locale)
    assert {c.original: c.corrected for c in r.corrected_terms} == case.expected


@pytest.mark.parametrize(
    "case", list(_params(CATEGORY_CASES, _CATEGORY_LIMITATIONS, "documented limitation"))
)
def test_category_cases(real_processor: QueryProcessor, case) -> None:
    assert real_processor.process(case.query, case.locale).category == case.expected


def test_vocabulary_was_built_from_training_queries_only(real_processor: QueryProcessor) -> None:
    assert real_processor.vocabulary.stats["query_splits_used"] == ["train"]
    for locale in ("us", "es", "jp"):
        assert real_processor.vocabulary.brands[locale]
    assert set(real_processor.vocabulary.categories) == {"us"}  # metadata is US-only


def test_normalisation_matches_phase1_on_validation_sample(
    real_processor: QueryProcessor, config: AppConfig
) -> None:
    table = (
        pq.read_table(
            config.data.outputs.esci_query_splits,
            columns=["query", "query_normalized", "product_locale", "dataset_split"],
            filters=[("dataset_split", "=", "validation")],
        )
        .to_pandas()
        .head(2000)
    )
    for query, expected, locale in zip(
        table["query"], table["query_normalized"], table["product_locale"], strict=True
    ):
        assert real_processor.process(query, locale).normalised_query == expected


def test_japanese_brand_prefix_compounds_stay_unmatched(real_processor: QueryProcessor) -> None:
    """Regression: dictionary prefix splitting was measured unreliable (see report)."""
    assert real_processor.process("ソニーテレビ", "jp").brand is None
    assert real_processor.process("ソニー テレビ", "jp").brand == "ソニー(SONY)"


def test_no_low_confidence_correction_reaches_retrieval_query(
    real_processor: QueryProcessor,
) -> None:
    for query in ["stair vaccumm", "adress book", "gater", "havic hs2"]:
        r = real_processor.process(query, "us")
        abstained = [p for p in r.processing_metadata.typo_proposals if p.decision != "applied"]
        assert abstained, query
        for p in abstained:
            assert p.original in r.retrieval_query.split()
            if r.corrected_query_variant is not None:
                assert p.original in r.corrected_query_variant.split()
