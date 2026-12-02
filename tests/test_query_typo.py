"""Typo correction rules (fixture vocabulary, deterministic)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.query import QueryProcessor
from src.query.typo import AMBIGUOUS, APPLIED, TARGET_LOOKS_MISSPELLED, TypoCorrector
from src.utils.config import AppConfig
from tests.query_fixtures import ES_WORDS, US_WORDS, fixture_vocabulary


@pytest.fixture
def corrector(config: AppConfig) -> TypoCorrector:
    return TypoCorrector(
        US_WORDS, config.query.typo, "en", protected={"bombas"}, also_known=[ES_WORDS]
    )


@pytest.mark.parametrize(
    ("typo", "expected"),
    [
        ("bluetoth", "bluetooth"),
        ("keybaord", "keyboard"),
        ("wireles", "wireless"),
        ("headphnoes", "headphones"),
    ],
)
def test_corrects_clear_typos_with_scores(
    corrector: TypoCorrector, typo: str, expected: str
) -> None:
    correction = corrector.correct(typo)
    assert correction is not None
    assert correction.original == typo and correction.corrected == expected
    assert 0.8 <= correction.similarity < 1 and correction.edit_distance >= 1
    assert correction.candidate_frequency == US_WORDS[expected]
    assert correction.confidence >= 0.75


@pytest.mark.parametrize(
    ("token", "reason"),
    [
        ("speaker", "known catalogue word"),
        ("samsung", "known catalogue word / brand"),
        ("bombas", "protected brand"),
        ("x100f", "digits / model code"),
        ("rtx4070", "digits / model code"),
        ("12345", "number"),
        ("chrg", "shorter than min_token_length"),
        ("sharpies", "plural of a known word"),
        ("bolso", "known in another locale (Spanish)"),
        ("zzzzzzzz", "no close candidate"),
        ("ñandú", "not in the English alphabet"),
    ],
)
def test_false_corrections_are_avoided(corrector: TypoCorrector, token: str, reason: str) -> None:
    assert corrector.correct(token) is None, reason


def test_ambiguous_candidates_abstain_but_are_recorded(config: AppConfig) -> None:
    corrector = TypoCorrector({"mouse": 1000, "house": 900}, config.query.typo, "en")
    decision = corrector.decide("gouse")
    assert decision is not None and decision.correction is None
    proposal = decision.proposal
    assert proposal.decision == AMBIGUOUS
    assert {proposal.candidate, proposal.runner_up} == {"mouse", "house"}
    assert proposal.confidence < 0.75


def test_confidence_margin_includes_nearly_as_similar_candidates(config: AppConfig) -> None:
    # "adress": "address" (insert) and "dress" (delete) are both one edit away.
    counts = {"address": 400, "dress": 9000}
    decision = TypoCorrector(counts, config.query.typo, "en").decide("adress")
    assert decision is not None and decision.proposal.decision == AMBIGUOUS
    assert decision.correction is None


def test_dominant_candidate_is_applied(config: AppConfig) -> None:
    decision = TypoCorrector({"mouse": 5000, "house": 100}, config.query.typo, "en").decide("gouse")
    assert decision is not None and decision.proposal.decision == APPLIED
    assert decision.correction is not None and decision.correction.corrected == "mouse"


def test_plural_of_the_best_word_is_not_a_competitor(config: AppConfig) -> None:
    counts = {"headlight": 900, "headlights": 1100}
    correction = TypoCorrector(counts, config.query.typo, "en").correct("headloght")
    assert correction is not None and correction.corrected == "headlight"
    assert correction.confidence == 1.0


def test_target_that_looks_misspelled_is_rejected(config: AppConfig) -> None:
    counts = {"vaccum": 30, "vacuum": 5000}  # the catalogue itself contains "vaccum"
    decision = TypoCorrector(counts, config.query.typo, "en").decide("vaccumm")
    assert decision is not None
    assert decision.proposal.decision == TARGET_LOOKS_MISSPELLED
    assert decision.correction is None


def test_similarity_threshold_is_respected(config: AppConfig) -> None:
    strict = TypoCorrector(US_WORDS, replace(config.query.typo, min_similarity=0.95), "en")
    decision = strict.decide("bluetoth")
    assert decision is not None and decision.correction is None


def test_results_are_deterministic(corrector: TypoCorrector) -> None:
    assert corrector.decide("bluetoth") == corrector.decide("bluetoth")


def test_unsupported_language_raises(config: AppConfig) -> None:
    with pytest.raises(ValueError):
        TypoCorrector({}, config.query.typo, "ja")


# --------------------------------------------------------------------------- #
# Integration with the processor
# --------------------------------------------------------------------------- #
def _processor(config: AppConfig, **word_counts: int) -> QueryProcessor:
    vocab = fixture_vocabulary()
    vocab.word_counts["us"] = {**vocab.word_counts["us"], **word_counts}
    return QueryProcessor(config.query, vocab)


def test_low_confidence_proposals_never_alter_retrieval_query(config: AppConfig) -> None:
    r = _processor(config, mouse=1000, house=900).process("gouse pad under $20", "us")
    assert r.corrected_terms == []
    assert r.retrieval_query == "gouse pad"
    assert r.corrected_query_variant is None
    (proposal,) = r.processing_metadata.typo_proposals
    assert (proposal.original, proposal.decision) == ("gouse", AMBIGUOUS)


def test_all_proposals_are_preserved_in_metadata(config: AppConfig) -> None:
    r = _processor(config, mouse=1000, house=900).process("bluetoth gouse", "us")
    decisions = {p.original: p.decision for p in r.processing_metadata.typo_proposals}
    assert decisions == {"bluetoth": APPLIED, "gouse": AMBIGUOUS}
    assert [c.original for c in r.corrected_terms] == ["bluetoth"]
    assert r.retrieval_query == "bluetoth gouse"
    assert r.corrected_query_variant == "bluetooth gouse"


def test_brands_models_and_numbers_are_protected_in_queries(config: AppConfig) -> None:
    r = _processor(config).process("samsung galaxy s25 x100f 12345 under armour", "us")
    assert r.corrected_terms == [] and r.processing_metadata.typo_proposals == []
    assert r.retrieval_query == r.normalised_query


def test_typo_correction_can_be_disabled(config: AppConfig) -> None:
    cfg = replace(config.query, typo=replace(config.query.typo, enabled=False))
    r = QueryProcessor(cfg, fixture_vocabulary()).process("bluetoth speaker", "us")
    assert r.corrected_terms == [] and r.processing_metadata.typo_proposals == []
    assert r.processing_metadata.skipped["typo"] == "disabled"


def test_plural_of_the_target_does_not_make_it_look_misspelled(config: AppConfig) -> None:
    counts = {"capsule": 300, "capsules": 9000}
    correction = TypoCorrector(counts, config.query.typo, "en").correct("capsul")
    assert correction is not None and correction.corrected == "capsule"
