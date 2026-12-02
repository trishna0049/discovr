"""Additional-query-variant strategy: corrections never replace the primary query."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.query import QueryProcessor
from src.query.schema import Correction, ProcessingMetadata, StructuredQuery
from src.query.typo import AMBIGUOUS, APPLIED
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary


def _processor(config: AppConfig, **word_counts: int) -> QueryProcessor:
    vocab = fixture_vocabulary()
    vocab.word_counts["us"] = {**vocab.word_counts["us"], **word_counts}
    return QueryProcessor(config.query, vocab)


@pytest.fixture
def processor(config: AppConfig) -> QueryProcessor:
    # "house"/"mouse" make "gouse" ambiguous; "santana" makes a wrong-but-confident
    # correction possible ("saltana" was meant as "sultana").
    return _processor(config, mouse=1000, house=900, santana=500)


def test_no_correction_means_no_variant(processor: QueryProcessor) -> None:
    r = processor.process("wireless keyboard", "us")
    assert r.processing_metadata.typo_proposals == []
    assert r.corrected_terms == [] and r.corrected_query_variant is None
    assert r.retrieval_query == r.normalised_query == "wireless keyboard"


def test_one_correction_creates_one_variant(processor: QueryProcessor) -> None:
    r = processor.process("bluetoth speaker", "us")
    assert r.retrieval_query == "bluetoth speaker"
    assert r.corrected_query_variant == "bluetooth speaker"
    assert [p.decision for p in r.processing_metadata.typo_proposals] == [APPLIED]


def test_multiple_corrections_create_a_single_deterministic_variant(
    processor: QueryProcessor,
) -> None:
    r = processor.process("bluetoth headphnoes keybaord", "us")
    assert r.retrieval_query == "bluetoth headphnoes keybaord"
    assert r.corrected_query_variant == "bluetooth headphones keyboard"  # all applied, in order
    assert [c.original for c in r.corrected_terms] == ["bluetoth", "headphnoes", "keybaord"]
    again = processor.process("bluetoth headphnoes keybaord", "us")
    assert again.corrected_query_variant == r.corrected_query_variant


def test_mixed_proposals_only_apply_confident_corrections(processor: QueryProcessor) -> None:
    r = processor.process("bluetoth gouse keybaord", "us")
    decisions = [(p.original, p.decision) for p in r.processing_metadata.typo_proposals]
    assert decisions == [("bluetoth", APPLIED), ("gouse", AMBIGUOUS), ("keybaord", APPLIED)]
    assert r.retrieval_query == "bluetoth gouse keybaord"
    assert r.corrected_query_variant == "bluetooth gouse keyboard"  # "gouse" left untouched


def test_uncertain_correction_creates_no_variant(processor: QueryProcessor) -> None:
    r = processor.process("gouse pad", "us")
    assert r.corrected_query_variant is None
    assert r.retrieval_query == "gouse pad"
    assert r.processing_metadata.typo_proposals[0].decision == AMBIGUOUS


def test_incorrect_but_confident_correction_cannot_replace_the_original(
    processor: QueryProcessor,
) -> None:
    r = processor.process("saltana raisins", "us")  # "sultana" intended; "santana" is wrong
    assert r.corrected_query_variant == "santana raisins"  # offered only as an extra query
    assert r.retrieval_query == "saltana raisins"  # the primary query is the original
    assert r.normalised_query == "saltana raisins"
    assert r.original_query == "saltana raisins"
    assert "santana" not in r.query_tokens  # tokens/signals come from the uncorrected text


def test_price_is_removed_from_both_queries(processor: QueryProcessor) -> None:
    r = processor.process("bluetoth speaker under $50", "us")
    assert r.retrieval_query == "bluetoth speaker"
    assert r.corrected_query_variant == "bluetooth speaker"
    assert r.max_price == 50.0


def test_no_variant_for_spanish_or_japanese(processor: QueryProcessor) -> None:
    assert processor.process("zapatillas runing", "es").corrected_query_variant is None
    assert processor.process("bluetoth スピーカー", "jp").corrected_query_variant is None


def test_schema_rejects_inconsistent_variants() -> None:
    meta = ProcessingMetadata(language_source="locale", language_confident=True)
    base = {
        "original_query": "x",
        "normalised_query": "x",
        "retrieval_query": "x",
        "language": "en",
        "processing_metadata": meta,
    }
    with pytest.raises(ValidationError, match="requires applied corrections"):
        StructuredQuery(**base, corrected_query_variant="y")
    fix = Correction(
        original="x",
        corrected="y",
        similarity=0.8,
        edit_distance=1,
        candidate_frequency=10,
        confidence=1.0,
    )
    with pytest.raises(ValidationError, match="must differ"):
        StructuredQuery(**base, corrected_terms=[fix], corrected_query_variant="x")
    ok = StructuredQuery(**base, corrected_terms=[fix], corrected_query_variant="y")
    assert ok.retrieval_query == "x" and ok.corrected_query_variant == "y"
