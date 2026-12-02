"""Retrieval tokenisation, BM25 scoring and corpus construction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from src.retrieval.bm25 import BM25Scorer, compute_idf, top_k
from src.retrieval.corpus import CorpusStats, document_text, iter_locale_documents
from src.retrieval.tokenization import analyze, tokenizer_signature
from src.utils.config import AppConfig, BM25Params
from tests.retrieval_fixtures import write_catalogue


@pytest.fixture
def tok(config: AppConfig):
    return config.retrieval.tokenization


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def test_english_words_and_case_folding(tok) -> None:
    assert analyze("Wireless  Noise-Cancelling HEADPHONES", tok)[:1] == ["wireless"]
    assert "headphones" in analyze("Wireless  Noise-Cancelling HEADPHONES", tok)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("WH-1000XM4", {"wh-1000xm4", "wh1000xm4", "wh", "1000xm4"}),
        ("WH1000XM4", {"wh1000xm4", "wh", "1000", "xm", "4"}),
        ("iPhone16", {"iphone16", "iphone", "16"}),
        ("RTX4070", {"rtx4070", "rtx", "4070"}),
    ],
)
def test_product_codes_are_preserved_and_expanded(tok, text: str, expected: set[str]) -> None:
    terms = analyze(text, tok)
    assert terms[0] == text.casefold()
    assert expected <= set(terms)


def test_hyphenated_and_compact_codes_share_terms(tok) -> None:
    assert set(analyze("WH-1000XM4", tok)) & set(analyze("WH1000XM4", tok)) >= {"wh1000xm4"}


def test_spanish_keeps_accents_and_does_not_translate(tok) -> None:
    assert analyze("Auriculares Inalámbricos Niño", tok) == ["auriculares", "inalámbricos", "niño"]


def test_japanese_runs_and_bigrams(tok) -> None:
    terms = analyze("ソニーテレビ", tok)
    assert terms[0] == "ソニーテレビ"
    assert {"ソニ", "ニー", "テレ", "レビ"} <= set(terms)
    runs_only = replace(tok, japanese_mode="runs")
    assert analyze("ソニーテレビ", runs_only) == ["ソニーテレビ"]


def test_unicode_width_folding_matches_phase2(tok) -> None:
    assert analyze("ｉＰｈｏｎｅ　１６", tok)[:2] == ["iphone", "16"]
    assert analyze("bowers &amp; wilkins", tok) == ["bowers", "wilkins"]


@pytest.mark.parametrize("text", ["", "   ", None, "!!! --- ???", "​"])
def test_empty_and_punctuation_only_text(tok, text) -> None:
    assert analyze(text, tok) == []


def test_short_tokens_dropped_except_digits_and_decimals_kept(tok) -> None:
    assert analyze("a usb c 5 x", tok) == ["usb", "5"]
    assert analyze('15.6" laptop', tok) == ["15.6", "laptop"]


def test_tokenizer_signature_tracks_settings(tok) -> None:
    assert tokenizer_signature(tok) != tokenizer_signature(replace(tok, split_compounds=False))


# --------------------------------------------------------------------------- #
# BM25 scoring
# --------------------------------------------------------------------------- #
CORPUS = [
    ["wireless", "headphones", "sony"],
    ["bluetooth", "speaker", "wireless", "wireless"],
    ["usb", "cable"],
    ["sony", "tv"],
    [],
]


def _csr(corpus: list[list[str]]):
    vocab: dict[str, int] = {}
    postings: dict[int, list[tuple[int, int]]] = {}
    for doc, terms in enumerate(corpus):
        counts: dict[str, int] = {}
        for t in terms:
            counts[t] = counts.get(t, 0) + 1
        for t, tf in counts.items():
            postings.setdefault(vocab.setdefault(t, len(vocab)), []).append((doc, tf))
    indptr, docs, tfs = [0], [], []
    for tid in range(len(vocab)):
        for d, tf in postings[tid]:
            docs.append(d)
            tfs.append(tf)
        indptr.append(len(docs))
    return (
        vocab,
        np.array(indptr),
        np.array(docs, dtype=np.int32),
        np.array(tfs, dtype=np.uint16),
        np.array([len(d) for d in corpus], dtype=np.int32),
    )


@pytest.mark.parametrize(
    "query", [["wireless"], ["sony", "headphones"], ["wireless", "wireless"], ["absent"]]
)
def test_okapi_scores_match_rank_bm25(query: list[str]) -> None:
    vocab, indptr, docs, tfs, lengths = _csr(CORPUS)
    scorer = BM25Scorer(indptr, docs, tfs, lengths, BM25Params(k1=1.5, b=0.75, idf="okapi"))
    ours = scorer.score([vocab[t] for t in query if t in vocab])
    reference = BM25Okapi(CORPUS, k1=1.5, b=0.75).get_scores(query)
    np.testing.assert_allclose(ours, reference, rtol=1e-12, atol=1e-12)


def test_lucene_idf_is_always_positive() -> None:
    idf = compute_idf(np.array([1, 50, 99, 100]), 100, "lucene")
    assert np.all(idf > 0) and np.all(np.diff(idf) < 0)
    with pytest.raises(ValueError):
        compute_idf(np.array([1]), 10, "tfidf")


def test_top_k_is_deterministic_with_ties_and_masks() -> None:
    scores = np.array([0.0, 2.0, 5.0, 2.0, 5.0, 1.0])
    ids, values = top_k(scores, 3)
    assert ids.tolist() == [2, 4, 1] and values.tolist() == [5.0, 5.0, 2.0]
    ids, _ = top_k(scores, 10)
    assert ids.tolist() == [2, 4, 1, 3, 5]  # zero-score docs never returned
    ids, _ = top_k(scores, 2, mask=np.array([True, True, False, True, False, True]))
    assert ids.tolist() == [1, 3]
    assert top_k(np.zeros(4), 3)[0].size == 0


def test_inconsistent_arrays_are_rejected() -> None:
    with pytest.raises(ValueError):
        BM25Scorer(
            np.array([0, 5]),
            np.zeros(3, np.int32),
            np.zeros(3, np.uint16),
            np.ones(2, np.int32),
            BM25Params(1.2, 0.75, "lucene"),
        )


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
FIELDS = ("product_title", "product_brand", "product_color", "product_bullet_point")


def test_document_text_skips_placeholders_and_missing_fields() -> None:
    row = {
        "product_title": "Case",
        "product_brand": "Generic",
        "brand_is_placeholder": True,
        "product_color": None,
        "product_bullet_point": "  ",
    }
    assert document_text(row, FIELDS) == "Case"
    row["brand_is_placeholder"] = False
    row["product_color"] = "Red"
    assert document_text(row, FIELDS) == "Case | Generic | Red"


def test_locale_documents_are_separate_deduplicated_and_ordered(
    config: AppConfig, tmp_path: Path
) -> None:
    path = write_catalogue(tmp_path / "products.parquet")
    cfg = replace(config.retrieval.corpus, fields=FIELDS)
    stats = CorpusStats()
    batches = list(iter_locale_documents(path, "us", cfg, 3, stats))
    ids = [pid for b in batches for pid in b.product_ids]
    assert ids == ["U1", "U2", "U3", "U4", "U5", "U6", "U7"]  # catalogue order, one U1
    assert stats.duplicate_keys_skipped == 1 and stats.documents == 7
    assert stats.placeholder_brands_skipped == 1
    flat = {
        pid: (b.titles[i], b.brands[i], b.brand_keys[i], b.texts[i])
        for b in batches
        for i, pid in enumerate(b.product_ids)
    }
    assert flat["U2"][1] is None and flat["U2"][2] is None  # placeholder brand removed
    assert "Generic" not in flat["U2"][3]
    assert flat["U1"][0].startswith("Sony WH-1000XM4")  # first occurrence kept
    es_ids = [
        pid
        for b in iter_locale_documents(path, "es", cfg, 10, CorpusStats())
        for pid in b.product_ids
    ]
    assert es_ids == ["E1", "E2", "U1"]  # same ASIN in another locale is a separate document


def test_missing_title_still_produces_a_document(config: AppConfig, tmp_path: Path) -> None:
    path = write_catalogue(tmp_path / "products.parquet")
    stats = CorpusStats()
    batches = list(
        iter_locale_documents(
            path, "jp", replace(config.retrieval.corpus, fields=FIELDS), 10, stats
        )
    )
    texts = dict(zip(batches[0].product_ids, batches[0].texts, strict=True))
    assert texts["J3"] == "テスト 商品" and stats.empty_documents == 0
    assert "ノーブランド品" not in texts["J2"]


def test_scope_restriction(config: AppConfig, tmp_path: Path) -> None:
    path = write_catalogue(tmp_path / "products.parquet")
    stats = CorpusStats()
    allowed = {("us", "U3"), ("us", "U5")}
    ids = [
        pid
        for b in iter_locale_documents(path, "us", config.retrieval.corpus, 10, stats, allowed)
        for pid in b.product_ids
    ]
    assert ids == ["U3", "U5"] and stats.out_of_scope_skipped == 5
