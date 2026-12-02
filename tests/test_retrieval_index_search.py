"""BM25 index persistence and search behaviour (tiny fixture catalogue)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.query import QueryProcessor
from src.retrieval import index as index_module
from src.retrieval.index import (
    BM25Index,
    IndexCorruptedError,
    IndexIncompatibleError,
    IndexNotFoundError,
    build_index,
    inspect_index,
    locale_dir,
)
from src.retrieval.search import (
    BOTH,
    CORRECTED,
    ORIGINAL,
    BM25SearchEngine,
    VariantHits,
    merge_variants,
    search_products,
)
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary
from tests.retrieval_fixtures import retrieval_config


@pytest.fixture
def cfg(config: AppConfig, tmp_path: Path) -> AppConfig:
    built = retrieval_config(config, tmp_path)
    for locale in built.retrieval.locales:
        build_index(built, locale)
    return built


@pytest.fixture
def engine(cfg: AppConfig, config: AppConfig) -> BM25SearchEngine:
    vocab = fixture_vocabulary()
    vocab.word_counts["us"] = {**vocab.word_counts["us"], "bluetooth": 5000, "speaker": 8000}
    return BM25SearchEngine(cfg, processor=QueryProcessor(config.query, vocab))


# --------------------------------------------------------------------------- #
# Index construction and persistence
# --------------------------------------------------------------------------- #
def test_locale_indexes_are_separate(cfg: AppConfig) -> None:
    counts = {loc: BM25Index.load(cfg, loc).n_docs for loc in ("us", "es", "jp")}
    assert counts == {"us": 7, "es": 3, "jp": 3}
    us = BM25Index.load(cfg, "us")
    assert us.docs["product_id"].to_pylist() == ["U1", "U2", "U3", "U4", "U5", "U6", "U7"]
    assert us.manifest["stats"]["duplicate_keys_skipped"] == 1


def test_builds_are_deterministic(cfg: AppConfig, tmp_path: Path) -> None:
    first = json.loads((locale_dir(cfg, "us") / "manifest.json").read_text(encoding="utf-8"))
    build_index(cfg, "us")
    second = json.loads((locale_dir(cfg, "us") / "manifest.json").read_text(encoding="utf-8"))
    assert first["files"] == second["files"]  # identical bytes and checksums
    assert first["stats"] == second["stats"]


def test_reload_and_term_lookup(cfg: AppConfig) -> None:
    index = BM25Index.load(cfg, "us", verify_checksums=True)
    ids, unknown = index.term_ids(["wireless", "wireless", "zzzunknown"])
    assert len(ids) == 2 and ids[0] == ids[1] and unknown == ["zzzunknown"]
    terms = (locale_dir(cfg, "us") / "terms.txt").read_text(encoding="utf-8").split()
    assert terms[ids[0]] == "wireless"
    assert inspect_index(cfg, "us", verify_checksums=True)["status"].startswith("ok")


def test_missing_index(cfg: AppConfig, tmp_path: Path) -> None:
    other = replace(
        cfg,
        retrieval=replace(cfg.retrieval, index=replace(cfg.retrieval.index, dir=tmp_path / "none")),
    )
    with pytest.raises(IndexNotFoundError):
        BM25Index.load(other, "us")


def test_truncated_file_is_detected(cfg: AppConfig) -> None:
    path = locale_dir(cfg, "us") / "postings_doc.npy"
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(IndexCorruptedError, match="bytes"):
        BM25Index.load(cfg, "us")


def test_corrupted_content_is_detected_by_checksum(cfg: AppConfig) -> None:
    path = locale_dir(cfg, "us") / "postings_tf.npy"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    BM25Index.load(cfg, "us")  # same size: only the checksum can tell
    with pytest.raises(IndexCorruptedError, match="checksum"):
        BM25Index.load(cfg, "us", verify_checksums=True)


def test_unreadable_manifest(cfg: AppConfig) -> None:
    (locale_dir(cfg, "us") / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexCorruptedError, match="manifest"):
        BM25Index.load(cfg, "us")


def test_incompatible_versions_and_settings(cfg: AppConfig) -> None:
    manifest_path = locale_dir(cfg, "us") / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IndexIncompatibleError, match="format_version"):
        BM25Index.load(cfg, "us")
    changed = replace(
        cfg,
        retrieval=replace(
            cfg.retrieval, tokenization=replace(cfg.retrieval.tokenization, japanese_mode="runs")
        ),
    )
    with pytest.raises(IndexIncompatibleError, match="tokenizer"):
        BM25Index.load(changed, "jp")


def test_changed_source_catalogue_makes_index_stale(cfg: AppConfig) -> None:
    products = cfg.data.outputs.esci_products
    stat = products.stat()
    os.utime(products, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    with pytest.raises(IndexIncompatibleError, match="source"):
        BM25Index.load(cfg, "es")
    assert "IndexIncompatibleError" in inspect_index(cfg, "es")["status"]


def test_failed_rebuild_keeps_previous_index(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(index_module, "_build_into", boom)
    with pytest.raises(RuntimeError):
        build_index(cfg, "us")
    assert BM25Index.load(cfg, "us").n_docs == 7
    assert not [p for p in cfg.retrieval.index.dir.iterdir() if p.name.startswith(".")]


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def ids(response) -> list[str]:
    return [r.product_id for r in response.results]


def test_exact_and_partial_matches(engine: BM25SearchEngine) -> None:
    assert ids(engine.search("usb c cable 6ft fast charging", "us"))[0] == "U4"
    assert ids(engine.search("graphics", "us")) == ["U5"]


def test_brand_and_model_queries(engine: BM25SearchEngine) -> None:
    assert ids(engine.search("sony", "us"))[0] == "U1"
    for query in ["wh-1000xm4", "WH1000XM4", "wh 1000xm4"]:
        assert ids(engine.search(query, "us"))[0] == "U1", query
    assert ids(engine.search("rtx 4070", "us"))[0] == "U5"
    assert ids(engine.search("galaxy s25", "us"))[0] == "U6"


def test_placeholder_brand_is_not_searchable(engine: BM25SearchEngine) -> None:
    assert "U2" not in ids(engine.search("generic", "us"))


def test_locales_do_not_mix(engine: BM25SearchEngine) -> None:
    assert ids(engine.search("wh-1000xm4", "es")) == ["U1"]
    assert engine.search("wh-1000xm4", "es").results[0].product_locale == "es"
    assert ids(engine.search("ソニー", "jp"))[0] == "J1"
    assert ids(engine.search("ヘッドホン", "jp")) == ["J1"]  # bigram overlap inside the run


def test_price_filter_is_reported_unsupported(engine: BM25SearchEngine) -> None:
    response = engine.search("usb c cable under $20", "us")
    assert response.unsupported_filters == {
        "price": "the ESCI product catalogue has no price field"
    }
    assert response.retrieval_query == "usb c cable"
    assert ids(response)[0] == "U4"


@pytest.mark.parametrize("query", ["", "   ", "!!!"])
def test_empty_queries_return_nothing(engine: BM25SearchEngine, query: str) -> None:
    response = engine.search(query, "us")
    assert response.results == [] and response.total_candidates == 0


def test_unknown_queries(engine: BM25SearchEngine) -> None:
    response = engine.search("zzqx", "us")
    assert response.results == [] and response.unknown_terms == {"original": ["zzqx"]}


def test_top_k_limit_and_ranks(engine: BM25SearchEngine) -> None:
    response = engine.search("wireless case", "us", top_k=2)
    assert len(response.results) == 2 and [r.rank for r in response.results] == [1, 2]
    with pytest.raises(ValueError):
        engine.search("case", "us", top_k=0)


def test_original_query_retrieval(engine: BM25SearchEngine) -> None:
    response = engine.search("wireless mouse", "us")
    assert response.corrected_query_variant is None
    first = response.results[0]
    assert first.product_id == "U7" and first.matched_query_variant == ORIGINAL
    assert first.corrected_query_score is None and first.score == 1.0


def test_corrected_variant_retrieval_is_additional(engine: BM25SearchEngine) -> None:
    response = engine.search("bluetoth speaker", "us")
    assert response.retrieval_query == "bluetoth speaker"
    assert response.corrected_query_variant == "bluetooth speaker"
    hit = response.results[0]
    assert hit.product_id == "U3" and hit.matched_query_variant == BOTH
    assert hit.original_query_score is not None and hit.corrected_query_score is not None
    assert hit.corrected_query_score > hit.original_query_score  # "bluetooth" only matches here
    assert set(response.candidates_per_variant) == {ORIGINAL, CORRECTED}


def test_no_variant_search_when_disabled(engine: BM25SearchEngine, cfg: AppConfig) -> None:
    off = replace(
        cfg,
        retrieval=replace(
            cfg.retrieval, search=replace(cfg.retrieval.search, use_corrected_variant=False)
        ),
    )
    response = BM25SearchEngine(off, processor=engine.processor).search("bluetoth speaker", "us")
    assert set(response.candidates_per_variant) == {ORIGINAL}


def test_results_are_deduplicated_and_stable(engine: BM25SearchEngine) -> None:
    first = engine.search("bluetoth speaker case", "us")
    assert len(ids(first)) == len(set(ids(first)))
    second = engine.search("bluetoth speaker case", "us")
    assert first.results == second.results


def test_brand_filter_restricts_to_product_brands(engine: BM25SearchEngine, cfg: AppConfig) -> None:
    on = replace(
        cfg,
        retrieval=replace(
            cfg.retrieval, search=replace(cfg.retrieval.search, apply_brand_filter=True)
        ),
    )
    response = BM25SearchEngine(on, processor=engine.processor).search("sony wireless", "us")
    assert ids(response) == ["U1"] and response.applied_filters["brand"] == ["sony"]


def test_structured_query_input_and_locale_checks(engine: BM25SearchEngine) -> None:
    structured = engine.processor.process("usb cable", "us")
    assert ids(engine.search(structured))[0] == "U4"
    assert ids(search_products(structured, engine=engine))[0] == "U4"
    with pytest.raises(ValueError, match="does not match"):
        engine.search(structured, "es")
    with pytest.raises(ValueError, match="not configured"):
        engine.search("cable", "fr")


def test_response_metadata(engine: BM25SearchEngine) -> None:
    response = engine.search("usb cable", "us")
    assert response.index_version == index_module.INDEX_FORMAT_VERSION
    assert len(response.index_fingerprint) == 16
    assert set(response.timing_ms) == {
        "query_processing",
        "index_load",
        "bm25_scoring",
        "merge_and_lookup",
        "total",
    }
    assert response.results[0].snippet == "USB C Cable 6ft Fast Charging"


def test_merge_normalises_per_variant_scores() -> None:
    hits = {
        ORIGINAL: VariantHits(np.array([1, 2]), np.array([10.0, 5.0]), 2, []),
        CORRECTED: VariantHits(np.array([3, 1]), np.array([4.0, 2.0]), 2, []),
    }
    merged = merge_variants(hits, "max_normalized", 1.0)
    assert [(h.doc_id, h.score, h.variant) for h in merged] == [
        (1, 1.0, BOTH),
        (3, 1.0, CORRECTED),
        (2, 0.5, ORIGINAL),
    ]  # tie at 1.0 broken by raw original score
    assert [h.doc_id for h in merge_variants(hits, "original_only", 1.0)] == [1, 2]
    weighted = merge_variants(hits, "max_normalized", 0.5)
    assert next(h for h in weighted if h.doc_id == 3).score == 0.5
