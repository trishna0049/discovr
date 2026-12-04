"""Reciprocal Rank Fusion, semantic/hybrid search engines and hybrid evaluation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.query import QueryProcessor
from src.retrieval.fusion import (
    BM25_CORRECTED,
    BM25_ORIGINAL,
    SEMANTIC_CORRECTED,
    SEMANTIC_ORIGINAL,
    RankedList,
    SourceHit,
    reciprocal_rank_fusion,
    rrf_contribution,
)
from src.retrieval.hybrid import HybridSearchEngine
from src.retrieval.hybrid_evaluation import (
    QueryLists,
    build_systems,
    eval_metrics,
    evaluate_hybrid_locale,
    exact_search,
    paired_bootstrap,
    semantic_merge,
)
from src.retrieval.hybrid_report import render_semantic_report
from src.retrieval.index import build_index
from src.retrieval.search import BM25SearchEngine
from src.retrieval.semantic import (
    CORRECTED,
    ORIGINAL,
    SemanticSearchEngine,
    query_variants,
    search_semantic,
)
from src.retrieval.semantic_index import SemanticIndex, build_semantic_index
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary
from tests.semantic_fixtures import DIM, HashingBackend, fake_embedder, semantic_config
from tests.test_retrieval_evaluation import GAINS, _write_split_files


def rl(source: str, ids: list[str], scores: list[float] | None = None, locale: str = "us"):
    return RankedList(source, locale, ids, scores or [1.0 / (i + 1) for i in range(len(ids))])


# --------------------------------------------------------------------------- #
# RRF
# --------------------------------------------------------------------------- #
def test_rrf_scores_follow_the_formula() -> None:
    fused = reciprocal_rank_fusion(
        [rl(BM25_ORIGINAL, ["a", "b", "c"]), rl(SEMANTIC_ORIGINAL, ["b", "d"])], k=60
    )
    scores = {c.product_id: c.rrf_score for c in fused}
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert scores["c"] == pytest.approx(1 / 63)
    assert [c.product_id for c in fused] == ["b", "a", "d", "c"]
    assert rrf_contribution(1, 0) == 1.0
    with pytest.raises(ValueError):
        rrf_contribution(0, 60)


def test_rrf_uses_ranks_not_raw_scores() -> None:
    small = reciprocal_rank_fusion(
        [
            rl(BM25_ORIGINAL, ["a", "b"], [1000.0, 999.0]),
            rl(SEMANTIC_ORIGINAL, ["b", "a"], [0.9, 0.1]),
        ]
    )
    assert small[0].rrf_score == pytest.approx(small[1].rrf_score)  # symmetric ranks


def test_rrf_weights_and_zero_weight_provenance() -> None:
    lists = [rl(BM25_ORIGINAL, ["a"]), rl(SEMANTIC_ORIGINAL, ["b"])]
    fused = reciprocal_rank_fusion(lists, k=0, weights={BM25_ORIGINAL: 2.0, SEMANTIC_ORIGINAL: 0.0})
    assert [(c.product_id, c.rrf_score) for c in fused] == [("a", 2.0), ("b", 0.0)]
    assert fused[1].sources == {SEMANTIC_ORIGINAL: SourceHit(1, 1.0)}
    with pytest.raises(ValueError, match="negative"):
        reciprocal_rank_fusion(lists, weights={BM25_ORIGINAL: -1.0})
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion(lists, k=-1)


def test_rrf_deduplicates_and_keeps_per_source_provenance() -> None:
    fused = reciprocal_rank_fusion(
        [
            rl(BM25_ORIGINAL, ["a", "a", "b"], [5.0, 4.0, 3.0]),  # duplicate inside a list
            rl(SEMANTIC_ORIGINAL, ["b", "a"], [0.8, 0.7]),
        ],
        k=60,
    )
    by_id = {c.product_id: c for c in fused}
    assert len(fused) == 2
    assert by_id["a"].sources == {
        BM25_ORIGINAL: SourceHit(1, 5.0),
        SEMANTIC_ORIGINAL: SourceHit(2, 0.7),
    }
    assert by_id["b"].sources[BM25_ORIGINAL].rank == 2  # rank counts unique products
    assert by_id["a"].best_rank == 1


def test_same_product_in_two_locales_is_not_merged() -> None:
    fused = reciprocal_rank_fusion(
        [rl(BM25_ORIGINAL, ["U1"], locale="us"), rl(SEMANTIC_ORIGINAL, ["U1"], locale="es")]
    )
    assert sorted((c.product_id, c.locale) for c in fused) == [("U1", "es"), ("U1", "us")]


def test_rrf_ties_are_deterministic_regardless_of_input_order() -> None:
    a = [rl(BM25_ORIGINAL, ["x", "y"]), rl(SEMANTIC_ORIGINAL, ["y", "x"])]
    b = [rl(SEMANTIC_ORIGINAL, ["y", "x"]), rl(BM25_ORIGINAL, ["x", "y"])]
    ids_a = [c.product_id for c in reciprocal_rank_fusion(a)]
    assert ids_a == [c.product_id for c in reciprocal_rank_fusion(b)] == ["x", "y"]
    # equal score, equal best rank: more sources first, then product id
    fused = reciprocal_rank_fusion(
        [
            rl(BM25_ORIGINAL, ["q", "p"]),
            rl(SEMANTIC_ORIGINAL, ["p", "q"]),
            rl(BM25_CORRECTED, ["z"]),
        ]
    )
    assert [c.product_id for c in fused][:2] == ["p", "q"]


def test_rrf_depth_top_n_and_empty_lists() -> None:
    lists = [rl(BM25_ORIGINAL, ["a", "b", "c"]), rl(SEMANTIC_ORIGINAL, [])]
    assert [c.product_id for c in reciprocal_rank_fusion(lists, depth=2)] == ["a", "b"]
    assert len(reciprocal_rank_fusion(lists, top_n=1)) == 1
    assert reciprocal_rank_fusion([]) == []
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion([rl(BM25_ORIGINAL, ["a"]), rl(BM25_ORIGINAL, ["b"])])
    with pytest.raises(ValueError):
        RankedList(BM25_ORIGINAL, "us", ["a"], [])


# --------------------------------------------------------------------------- #
# Engines on the tiny catalogue
# --------------------------------------------------------------------------- #
@pytest.fixture
def cfg(config: AppConfig, tmp_path: Path) -> AppConfig:
    built = semantic_config(config, tmp_path)
    for locale in built.retrieval.locales:
        build_index(built, locale)
        build_semantic_index(built, locale, embedder=fake_embedder(built))
    return built


@pytest.fixture
def processor(config: AppConfig) -> QueryProcessor:
    return QueryProcessor(config.query, fixture_vocabulary())


@pytest.fixture
def backend() -> HashingBackend:
    return HashingBackend()


@pytest.fixture
def semantic(cfg: AppConfig, processor: QueryProcessor, backend) -> SemanticSearchEngine:
    return SemanticSearchEngine(cfg, embedder=fake_embedder(cfg, backend), processor=processor)


@pytest.fixture
def hybrid(cfg: AppConfig, processor, semantic) -> HybridSearchEngine:
    return HybridSearchEngine(cfg, semantic=semantic, processor=processor)


def test_semantic_search_returns_the_matching_product(semantic: SemanticSearchEngine) -> None:
    response = semantic.search("usb c cable fast charging", "us", top_k=3)
    assert response.results[0].product_id == "U4"
    assert [r.rank for r in response.results] == [1, 2, 3]
    assert response.searched_variants == {ORIGINAL: "usb c cable fast charging"}
    assert response.model["dimension"] == DIM and response.index_type == "flat"
    assert all(r.product_locale == "us" for r in response.results)


def test_semantic_search_respects_locale(semantic: SemanticSearchEngine) -> None:
    es = semantic.search("zapatillas nike", "es", top_k=10)
    assert {r.product_id for r in es.results} <= {"E1", "E2", "U1"}
    assert es.results[0].product_id == "E1"
    with pytest.raises(ValueError, match="locale"):
        semantic.search("x", "fr")


def test_original_and_corrected_variants_are_searched_separately(
    semantic: SemanticSearchEngine, backend: HashingBackend
) -> None:
    response = semantic.search("wireles headphones", "us", top_k=3)
    assert response.corrected_query_variant == "wireless headphones"
    assert response.searched_variants == {
        ORIGINAL: "wireles headphones",
        CORRECTED: "wireless headphones",
    }
    assert backend.calls[-1] == ["query: wireles headphones", "query: wireless headphones"]
    top = response.results[0]
    assert top.product_id == "U1" and top.matched_query_variant == "both"
    assert top.score == max(top.original_query_score, top.corrected_query_score)


def test_variant_rules(processor: QueryProcessor) -> None:
    sq = processor.process("wireles headphones", "us")
    assert query_variants(sq, True)[0] == {
        ORIGINAL: "wireles headphones",
        CORRECTED: "wireless headphones",
    }
    assert query_variants(sq, False)[1] == {CORRECTED: "disabled by configuration"}
    same = sq.model_copy(update={"corrected_query_variant": "wireles headphones"})
    assert query_variants(same, True)[1] == {CORRECTED: "identical to the original query"}
    empty = sq.model_copy(update={"retrieval_query": "", "corrected_query_variant": None})
    assert query_variants(empty, True)[0] == {}
    punct = sq.model_copy(update={"retrieval_query": "!!!", "corrected_query_variant": None})
    assert ORIGINAL in query_variants(punct, True)[1]
    assert query_variants(sq.model_copy(update={"retrieval_query": "ソニー"}), True)[0]


@pytest.mark.parametrize("query", ["", "   ", "!!!"])
def test_empty_queries_return_nothing(
    semantic: SemanticSearchEngine, hybrid: HybridSearchEngine, backend, query: str
) -> None:
    calls = len(backend.calls)
    assert semantic.search(query, "us").results == []
    assert hybrid.search(query, "us").results == []
    assert len(backend.calls) == calls  # the encoder is not called for empty queries


def test_price_and_category_are_reported_not_applied(semantic, hybrid) -> None:
    response = semantic.search("usb c cable under $20", "us")
    assert response.unsupported_filters == {
        "price": "the ESCI product catalogue has no price field"
    }
    assert response.results[0].product_id == "U4"
    assert hybrid.search("usb c cable under $20", "us").unsupported_filters == {
        "price": "the ESCI product catalogue has no price field"
    }


def test_structured_query_input_and_locale_checks(semantic, processor) -> None:
    sq = processor.process("usb cable", "us")
    assert semantic.search(sq).locale == "us"
    with pytest.raises(ValueError, match="does not match"):
        semantic.search(sq, "es")
    with pytest.raises(ValueError, match="top_k"):
        semantic.search(sq, top_k=0)
    assert search_semantic(sq, engine=semantic, top_k=2).top_k == 2


def test_brand_filter_restricts_semantic_candidates(cfg, processor) -> None:
    on = replace(cfg, semantic=replace(cfg.semantic, apply_brand_filter=True))
    engine = SemanticSearchEngine(on, embedder=fake_embedder(on), processor=processor)
    response = engine.search("sony headphones", "us", top_k=10)
    if response.applied_filters.get("brand"):
        assert {r.product_id for r in response.results} == {"U1"}
    else:  # pragma: no cover - depends on Phase 2 brand recognition
        pytest.skip("fixture vocabulary did not recognise the brand")


def test_hybrid_fuses_bm25_and_semantic_lists_with_provenance(hybrid, cfg, processor) -> None:
    response = hybrid.search("wireles headphones", "us", top_k=5)
    assert set(response.candidates_per_source) == {
        BM25_ORIGINAL,
        BM25_CORRECTED,
        SEMANTIC_ORIGINAL,
        SEMANTIC_CORRECTED,
    }
    top = response.results[0]
    assert top.product_id == "U1" and set(top.sources) == set(response.candidates_per_source)
    lists = hybrid.candidate_lists(processor.process("wireles headphones", "us"), "us").lists
    expected = sum(1 / (60 + lists[s].product_ids.index("U1") + 1) for s in lists)
    assert top.rrf_score == pytest.approx(expected, abs=1e-8)
    assert response.results == sorted(response.results, key=lambda r: -r.rrf_score)
    assert len({r.product_id for r in response.results}) == len(response.results)
    assert response.rrf_k == 60 and response.fused_candidates >= len(response.results)
    assert {"bm25_retrieval", "query_encoding", "fusion", "total"} <= set(response.timing_ms)


def test_hybrid_bm25_lists_match_the_phase3_engine(hybrid, cfg, processor) -> None:
    sq = processor.process("usb cable", "us")
    lists = hybrid.candidate_lists(sq, "us", 10).lists
    bm25 = BM25SearchEngine(cfg, processor)
    phase3 = bm25.retrieve(sq, bm25.index("us"), 10).hits[ORIGINAL]
    expected = bm25.index("us").docs["product_id"].take(phase3.doc_ids).to_pylist()
    assert list(lists[BM25_ORIGINAL].product_ids) == expected
    assert list(lists[BM25_ORIGINAL].scores) == phase3.scores.tolist()


def test_original_query_candidates_are_kept_when_a_correction_exists(hybrid) -> None:
    response = hybrid.search("wireles headphones", "us", top_k=20)
    by_id = {r.product_id: r for r in response.results}
    original_only = {
        pid for pid, r in by_id.items() if set(r.sources) & {BM25_ORIGINAL, SEMANTIC_ORIGINAL}
    }
    assert original_only  # candidates found by the original query stay in the pool


def test_hybrid_results_are_deterministic(hybrid) -> None:
    a = hybrid.search("phone case", "us", top_k=7)
    b = hybrid.search("phone case", "us", top_k=7)
    assert [r.model_dump() for r in a.results] == [r.model_dump() for r in b.results]


def test_hybrid_only_semantic_candidates_when_bm25_finds_nothing(hybrid) -> None:
    response = hybrid.search("zzqx", "us", top_k=3)
    assert response.candidates_per_source.get(BM25_ORIGINAL, 0) == 0
    assert len(response.results) == 3
    assert all(set(r.sources) == {SEMANTIC_ORIGINAL} for r in response.results)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def test_eval_metrics_add_ndcg_at_5() -> None:
    m = eval_metrics(["a", "x", "b"], {"a": "E", "b": "S"}, GAINS)
    assert m["ndcg@5"] == pytest.approx((1.0 + 0.1 / np.log2(4)) / (1.0 + 0.1 / np.log2(3)))
    assert m["recall@10"] == 1.0


def test_semantic_merge_and_systems_from_cached_lists() -> None:
    q = QueryLists(1, "q", "q", "q2")
    q.bm25 = {
        BM25_ORIGINAL: rl(BM25_ORIGINAL, ["a", "b"]),
        BM25_CORRECTED: rl(BM25_CORRECTED, ["c"]),
    }
    q.bm25_merged = ["a", "c", "b"]
    q.semantic = {
        SEMANTIC_ORIGINAL: rl(SEMANTIC_ORIGINAL, ["d", "a"], [0.9, 0.5]),
        SEMANTIC_CORRECTED: rl(SEMANTIC_CORRECTED, ["a", "e"], [0.95, 0.1]),
    }
    assert semantic_merge(q.semantic, 10) == ["a", "d", "e"]
    systems = build_systems(
        q,
        rrf_k=60,
        weights={},
        bm25_depth=100,
        semantic_depth=100,
        out_depth=100,
        ablations=True,
    )
    assert systems["bm25"] == ["a", "c", "b"]
    assert systems["hybrid"][0] == "a"
    assert set(systems["hybrid_corrected_only"]) == {"a", "c", "e"}
    assert set(systems["hybrid_original"]) == {"a", "b", "d"}
    assert systems["hybrid_semantic_depth20"] == systems["hybrid"]
    assert {f"hybrid_rrf_k{k}" for k in (10, 30, 60, 100)} <= set(systems)
    assert systems["hybrid_rrf_k60"] == systems["hybrid"]


def test_exact_search_matches_flat_index_with_chunking() -> None:
    from src.retrieval.semantic_index import index_from_embeddings, search_index

    rng = np.random.default_rng(1)
    emb = rng.normal(size=(257, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    queries = emb[:5]
    s1, i1 = exact_search(emb, queries, 10, doc_chunk=50)
    s2, i2 = search_index(index_from_embeddings(emb, "flat"), queries, 10)
    assert i1.tolist() == i2.tolist()
    np.testing.assert_allclose(s1, s2, atol=1e-5)


def test_paired_bootstrap_interval() -> None:
    out = paired_bootstrap([0.0] * 50, [1.0] * 50)
    assert out["mean_diff"] == out["ci95_low"] == out["ci95_high"] == 1.0
    noisy = paired_bootstrap([0.0, 1.0] * 50, [1.0, 0.0] * 50)
    assert noisy["ci95_low"] < 0 < noisy["ci95_high"]


def test_hybrid_evaluation_reads_validation_only(
    cfg: AppConfig, processor, semantic, tmp_path: Path, monkeypatch
) -> None:
    from src.retrieval.evaluation import load_judgements

    qp, ep = _write_split_files(tmp_path)
    cfg2 = replace(
        cfg,
        data=replace(
            cfg.data, outputs=replace(cfg.data.outputs, esci_query_splits=qp, esci_examples=ep)
        ),
    )
    reads: list = []
    original = pq.read_table

    def audited(*args, **kwargs):
        reads.append(kwargs.get("filters"))
        return original(*args, **kwargs)

    monkeypatch.setattr(pq, "read_table", audited)
    queries, labels, small = load_judgements(cfg2, "validation")
    assert reads and all(f == [("dataset_split", "=", "validation")] for f in reads)
    assert 4 not in labels and "secret" not in set(queries["query"])

    engine = HybridSearchEngine(cfg2, semantic=semantic, processor=processor)
    result = evaluate_hybrid_locale(
        engine,
        "us",
        queries,
        labels,
        small,
        GAINS,
        ablations=True,
        alt_index="exact",
        latency_queries=2,
    )
    m = result["metrics"]
    assert result["queries"] == 2
    assert {"bm25", "semantic", "hybrid", "semantic_alt_index", "hybrid_rrf_k10"} <= set(m)
    assert m["hybrid"]["full"]["recall@100"] == 1.0  # both judged E products retrieved
    assert m["bm25"]["full"]["queries"] == 2 and m["bm25"]["small"]["queries"] == 1
    assert result["alt_index_overlap_at_100"] == 1.0  # exact search == flat index
    assert result["latency_ms"]["queries"] == 2
    assert "hybrid_minus_bm25:ndcg@10" in result["paired_bootstrap"]
    report = render_semantic_report(
        {
            "generated_at": "now",
            "split": "validation",
            "relevance_gains": GAINS,
            "config": {
                "embedding": vars(cfg.embedding),
                "semantic": vars(cfg.semantic),
                "hybrid": vars(cfg.hybrid),
                "corpus_fields": list(cfg.retrieval.corpus.fields),
            },
            "semantic_indexes": {},
            "locales": {"us": {**result, "index_type": "flat"}},
        }
    )
    assert "## 3. Main results" in report and "| hybrid |" in report


def test_semantic_index_loads_without_reencoding(cfg, backend) -> None:
    calls = len(backend.calls)
    index = SemanticIndex.load(cfg, "jp")
    assert index.n_docs == 3 and len(backend.calls) == calls
