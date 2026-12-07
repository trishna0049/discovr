"""Phase 5 learning-to-rank: features, groups, XGBRanker, cold start, evaluation, A/B, MLflow."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.personalization.profiles import InteractionProfiles
from src.query import QueryProcessor
from src.ranking.candidates import (
    CANDIDATE_COLUMNS,
    CandidateSet,
    build_candidate_set,
    candidate_rows,
    fuse_lists,
    load_labels,
    metadata_categories_enabled,
    product_records,
    query_record,
    split_queries,
)
from src.ranking.evaluation import SYSTEMS, evaluate_locale, ranking_metrics, reranking_latency
from src.ranking.features import (
    BASE_FEATURES,
    USER_FEATURES,
    RankingFeatureBuilder,
    feature_names,
)
from src.ranking.model import (
    METADATA_CATEGORIES_KEY,
    RankerModel,
    RankerModelError,
    check_metadata_categories,
    group_sizes,
    sort_by_group,
    split_groups,
    train_ranker,
)
from src.ranking.ranker import (
    HYBRID_RRF,
    NON_PERSONALIZED,
    PERSONALIZED,
    PersonalizedRanker,
    rank_candidates,
)
from src.ranking.report import BINARY_NOTE, render_personalization_report
from src.retrieval.fusion import FusedCandidate, SourceHit
from src.retrieval.hybrid import HybridSearchEngine
from src.retrieval.index import build_index
from src.retrieval.semantic import SemanticSearchEngine
from src.retrieval.semantic_index import build_semantic_index
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary
from tests.semantic_fixtures import HashingBackend, fake_embedder, semantic_config

pytest.importorskip("xgboost")

SMALL_XGB = {
    "objective": "rank:ndcg",
    "ndcg_exp_gain": False,
    "n_estimators": 25,
    "learning_rate": 0.3,
    "max_depth": 3,
    "tree_method": "hist",
    "eval_metric": "ndcg@10",
    "early_stopping_rounds": 5,
    "n_jobs": 1,
}


# --------------------------------------------------------------------------- #
# Toy data
# --------------------------------------------------------------------------- #
def fc(pid: str, score: float, **sources: tuple[int, float]) -> FusedCandidate:
    return FusedCandidate(pid, "us", score, {s: SourceHit(r, v) for s, (r, v) in sources.items()})


def toy_set(split: str = "validation") -> CandidateSet:
    q1 = [
        fc("P1", 0.033, bm25_original=(1, 10.0), semantic_original=(2, 0.90)),
        fc("P2", 0.020, semantic_original=(1, 0.95)),
        fc("P3", 0.016, bm25_original=(2, 8.0)),
        fc("NEW", 0.015, bm25_original=(3, 5.0), bm25_corrected=(1, 6.0)),
    ]
    q2 = [fc("P3", 0.03, semantic_original=(1, 0.8)), fc("P4", 0.02, bm25_original=(1, 3.0))]
    cols: dict[str, list] = {c: [] for c in CANDIDATE_COLUMNS}
    for qid, fused in ((1, q1), (2, q2)):
        for k, v in candidate_rows(qid, fused).items():
            cols[k].extend(v)
    queries = pd.DataFrame(
        [
            {
                "query_id": 1,
                "query": "anker usb cable black",
                "retrieval_query": "anker usb cable black",
                "has_corrected_variant": True,
                "query_terms": ["anker", "usb", "cable", "black"],
                "query_brand_keys": ["anker"],
                "query_category": "cables",
                "attribute_terms": ["black"],
                "bm25_top_score": 10.0,
                "sem_top_score": 0.95,
            },
            {
                "query_id": 2,
                "query": "speaker",
                "retrieval_query": "speaker",
                "has_corrected_variant": False,
                "query_terms": ["speaker"],
                "query_brand_keys": [],
                "query_category": None,
                "attribute_terms": [],
                "bm25_top_score": 3.0,
                "sem_top_score": 0.8,
            },
        ]
    )
    products = pd.DataFrame(
        [
            {
                "product_id": "P1",
                "categories": ["electronics", "cables"],
                "brand_key": "anker",
                "title_terms": ["anker", "usb", "cable", "black"],
                "title_n_terms": 4,
                "doc_len": 10.0,
            },
            {
                "product_id": "P2",
                "categories": None,
                "brand_key": "sony",
                "title_terms": ["sony", "cable"],
                "title_n_terms": 2,
                "doc_len": 5.0,
            },
            {
                "product_id": "P3",
                "categories": None,
                "brand_key": None,
                "title_terms": ["speaker"],
                "title_n_terms": 1,
                "doc_len": 3.0,
            },
            {
                "product_id": "NEW",
                "categories": ["electronics", "cables"],
                "brand_key": "anker",
                "title_terms": ["anker", "cable"],
                "title_n_terms": 2,
                "doc_len": 4.0,
            },
            {
                "product_id": "P4",
                "categories": ["electronics", "speakers"],
                "brand_key": "jbl",
                "title_terms": ["jbl", "speaker"],
                "title_n_terms": 2,
                "doc_len": 6.0,
            },
        ]
    )
    return CandidateSet(split, "us", pd.DataFrame(cols), queries, products)


def toy_profiles() -> InteractionProfiles:
    rows = [("u_est", "us", "P1", "anker", "cables", "purchase", 5.0)] * 3 + [
        ("u_est", "us", "P2", "sony", None, "view", 1.0),
        ("u_est", "us", "P4", "jbl", "speakers", "click", 2.0),
        ("u_sparse", "us", "P2", "sony", None, "view", 1.0),
    ]
    columns = ["user_id", "locale", "product_id", "brand_key", "category", "interaction_type"]
    return InteractionProfiles(pd.DataFrame(rows, columns=[*columns, "weight"]))


def toy_model(feature_set: str, seed: int = 0) -> RankerModel:
    """A tiny trained model with the right feature contract (learns from rrf_rank)."""
    names = feature_names(feature_set)
    rng = np.random.default_rng(seed)
    n_q, per = 40, 8
    x = pd.DataFrame(rng.normal(size=(n_q * per, len(names))), columns=list(names)).astype(
        np.float32
    )
    x["rrf_rank"] = np.tile(np.arange(1, per + 1), n_q).astype(np.float32)
    y = (x["rrf_rank"] <= 2).astype(np.float32).to_numpy()
    qids = np.repeat(np.arange(n_q), per)
    return train_ranker(
        x, y, qids, feature_set=feature_set, params=SMALL_XGB, seed=1, early_stopping_fraction=0.2
    )


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def test_feature_order_is_fixed_and_personalised_extends_base() -> None:
    assert feature_names("base") == BASE_FEATURES
    assert feature_names("personalized") == BASE_FEATURES + USER_FEATURES
    assert len(set(BASE_FEATURES + USER_FEATURES)) == len(BASE_FEATURES + USER_FEATURES)
    with pytest.raises(ValueError):
        feature_names("other")
    with pytest.raises(ValueError):
        RankingFeatureBuilder("personalized")  # needs profiles


def test_base_query_product_features_and_missing_values() -> None:
    cs = toy_set()
    x = RankingFeatureBuilder("base").build("us", cs.candidates, cs.queries, cs.products)
    assert tuple(x.columns) == BASE_FEATURES and len(x) == len(cs.candidates)
    assert x.dtypes.unique().tolist() == [np.float32]
    r = x.iloc[0]  # q1, P1
    assert r["rrf_rank"] == 1 and r["n_sources"] == 2
    assert r["bm25_score_ratio"] == pytest.approx(1.0)
    assert r["sem_score_gap"] == pytest.approx(0.05)
    assert (
        r["brand_match"] == 1.0 and r["title_term_overlap"] == 1.0 and r["attribute_match"] == 1.0
    )
    p2 = x.iloc[1]
    assert (
        np.isnan(p2["bm25_score"])
        and np.isnan(p2["bm25_rank"])
        and np.isnan(p2["bm25_score_ratio"])
    )
    assert p2["brand_match"] == 0.0 and p2["attribute_match"] == 0.0
    p3 = x.iloc[2]
    assert np.isnan(p3["brand_match"]) and p3["product_has_brand"] == 0.0  # product without brand
    assert r["category_match"] == 1.0 and r["product_has_category"] == 1.0
    assert np.isnan(p2["category_match"]) and p2["product_has_category"] == 0.0  # no category
    q2 = x.iloc[4]
    assert np.isnan(q2["brand_match"]) and np.isnan(q2["attribute_match"])  # no query brand / attrs
    assert np.isnan(q2["category_match"])  # no query category
    assert x["locale_es"].eq(0).all() and x["locale_jp"].eq(0).all()


def test_category_match_uses_the_whole_category_path() -> None:
    cs = toy_set()
    cs.queries.at[0, "query_category"] = "electronics"
    x = RankingFeatureBuilder("base").build("us", cs.candidates, cs.queries, cs.products)
    assert x.iloc[0]["category_match"] == 1.0  # ancestor node matches
    cs.queries.at[0, "query_category"] = "speakers"
    x = RankingFeatureBuilder("base").build("us", cs.candidates, cs.queries, cs.products)
    assert x.iloc[0]["category_match"] == 0.0


def test_attribute_match_accepts_split_and_joined_forms() -> None:
    cs = toy_set()
    cs.queries.at[0, "attribute_terms"] = ["256gb 256 gb"]
    cs.products.at[0, "title_terms"] = ["256", "gb", "anker"]  # "256 GB" in the title
    cs.products.at[1, "title_terms"] = ["128gb", "128", "gb"]  # different capacity
    x = RankingFeatureBuilder("base").build("us", cs.candidates, cs.queries, cs.products)
    assert x.iloc[0]["attribute_match"] == 1.0 and x.iloc[1]["attribute_match"] == 0.0


def test_user_features_for_established_cold_and_new_products() -> None:
    cs = toy_set()
    x = RankingFeatureBuilder("personalized", toy_profiles()).build(
        "us", cs.candidates, cs.queries, cs.products, {1: "u_est", 2: "brand_new_user"}
    )
    assert tuple(x.columns) == BASE_FEATURES + USER_FEATURES
    p1 = x.iloc[0]
    assert p1["user_log_interactions"] == pytest.approx(np.log1p(5))
    assert p1["user_brand_affinity"] == pytest.approx(15 / 18)
    assert p1["user_top_brand_match"] == 1.0
    assert p1["user_product_log_weight"] == pytest.approx(np.log1p(15))
    assert p1["user_category_affinity"] == pytest.approx(15 / 18)
    assert np.isnan(x.iloc[1]["user_category_affinity"])  # product without category
    new = x.iloc[3]  # never interacted with: popularity unknown (NaN), not 0
    assert np.isnan(new["product_log_popularity"])
    assert new["brand_log_popularity"] == pytest.approx(np.log1p(15))
    assert new["user_product_log_weight"] == 0.0
    assert np.isnan(x.iloc[2]["user_brand_affinity"])  # product without brand
    cold = x.iloc[4:]  # query 2 belongs to a user without history
    assert cold[[c for c in USER_FEATURES if c.startswith("user_")]].isna().all().all()
    assert not np.isnan(cold.iloc[1]["product_log_popularity"])  # product features remain


def test_feature_builder_does_not_change_rows_or_inputs() -> None:
    cs = toy_set()
    before = cs.candidates.copy()
    x = RankingFeatureBuilder("personalized", toy_profiles()).build(
        "us", cs.candidates, cs.queries, cs.products, {}
    )
    pd.testing.assert_frame_equal(cs.candidates, before)
    assert x.index.equals(cs.candidates.index)


# --------------------------------------------------------------------------- #
# Groups, training, save / load
# --------------------------------------------------------------------------- #
def test_group_construction_requires_contiguous_queries() -> None:
    assert group_sizes([5, 5, 7, 7, 7, 9]).tolist() == [2, 3, 1]
    with pytest.raises(ValueError):
        group_sizes([5, 7, 5])
    order = sort_by_group([7, 5, 7, 5])
    assert np.asarray([7, 5, 7, 5])[order].tolist() == [5, 5, 7, 7]
    assert order.tolist() == [1, 3, 0, 2]  # stable within a query
    train, dev = split_groups(np.repeat(np.arange(20), 3), 0.2, seed=1)
    held = set(np.repeat(np.arange(20), 3)[dev])
    assert len(held) == 4 and not (set(np.repeat(np.arange(20), 3)[train]) & held)


def test_xgbranker_learns_ranks_and_saves_and_loads(tmp_path: Path) -> None:
    model = toy_model("base")
    meta = model.metadata["training"]
    assert meta["queries"] + meta["early_stopping_queries"] == 40
    assert model.metadata["feature_importance_gain"]["rrf_rank"] > 0.5
    x = pd.DataFrame(np.zeros((3, len(BASE_FEATURES))), columns=list(BASE_FEATURES)).astype(
        np.float32
    )
    x["rrf_rank"] = [3.0, 1.0, 2.0]
    scores = model.predict(x)
    assert np.argsort(-scores).tolist() == [1, 2, 0]
    model.save(tmp_path / "base")
    loaded = RankerModel.load(tmp_path / "base")
    assert loaded.feature_names == BASE_FEATURES and loaded.feature_set == "base"
    np.testing.assert_allclose(loaded.predict(x), scores, rtol=1e-6)
    with pytest.raises(RankerModelError):
        loaded.predict(x[list(reversed(x.columns))])  # feature order is enforced


def test_training_drops_all_zero_groups_and_sorts_rows() -> None:
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"]).astype(np.float32)
    qids = np.tile(np.arange(12), 10)  # interleaved: not contiguous
    y = (x["a"] > 0.5).astype(np.float32).to_numpy().copy()
    y[qids == 0] = 0  # one query without any relevant item
    model = train_ranker(
        x, y, qids, feature_set="toy", params=SMALL_XGB, seed=1, early_stopping_fraction=0.25
    )
    assert model.metadata["training"]["dropped_all_zero_queries"] >= 1


def test_corrupted_or_missing_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RankerModelError):
        RankerModel.load(tmp_path / "nothing")
    toy_model("base").save(tmp_path / "m")
    (tmp_path / "m" / "model.json").write_text("{}", "utf-8")
    with pytest.raises(RankerModelError):
        RankerModel.load(tmp_path / "m")


# --------------------------------------------------------------------------- #
# Re-ranking and cold start
# --------------------------------------------------------------------------- #
def test_rank_candidates_sorts_by_score_with_rrf_tiebreak_and_falls_back() -> None:
    order, scores = rank_candidates(None, pd.DataFrame(), [3, 1, 2])
    assert order.tolist() == [1, 2, 0] and scores is None

    class Fixed:
        def predict(self, _):
            return np.array([0.5, 0.9, 0.5], dtype=np.float32)

    order, scores = rank_candidates(Fixed(), pd.DataFrame(), [1, 3, 2])
    assert order.tolist() == [1, 0, 2]  # tie at 0.5 broken by RRF rank


@pytest.fixture
def ranker_cfg(config: AppConfig, tmp_path: Path) -> AppConfig:
    built = semantic_config(config, tmp_path)
    for locale in built.retrieval.locales:
        build_index(built, locale)
        build_semantic_index(built, locale, embedder=fake_embedder(built))
    # isolate: temporary ranking dir, and no Amazon-metadata category lookup (real data)
    enrichment = replace(built.experiments.metadata_enrichment, allowed_locales=())
    return replace(
        built,
        ranking=replace(built.ranking, dir=tmp_path / "ranking"),
        experiments=replace(built.experiments, metadata_enrichment=enrichment),
    )


@pytest.fixture
def hybrid(ranker_cfg: AppConfig, config: AppConfig) -> HybridSearchEngine:
    processor = QueryProcessor(config.query, fixture_vocabulary())
    semantic = SemanticSearchEngine(
        ranker_cfg, embedder=fake_embedder(ranker_cfg, HashingBackend()), processor=processor
    )
    return HybridSearchEngine(ranker_cfg, semantic=semantic, processor=processor)


@pytest.fixture(scope="module")
def models() -> dict[str, RankerModel]:
    return {"base": toy_model("base"), "personalized": toy_model("personalized", seed=1)}


def test_strategy_selection_for_cold_sparse_and_established_users(
    ranker_cfg, hybrid, models
) -> None:
    ranker = PersonalizedRanker(
        ranker_cfg,
        hybrid=hybrid,
        base_model=models["base"],
        personalized_model=models["personalized"],
        profiles=toy_profiles(),
    )
    assert ranker.strategy_for("u_est").name == PERSONALIZED
    sparse = ranker.strategy_for("u_sparse")
    assert (
        sparse.name == NON_PERSONALIZED and sparse.segment == "sparse" and "sparse" in sparse.reason
    )
    cold = ranker.strategy_for("someone_new")
    assert cold.name == NON_PERSONALIZED and cold.segment == "cold" and cold.history == 0
    assert ranker.strategy_for(None).reason.startswith("anonymous")
    no_pers = PersonalizedRanker(
        ranker_cfg, hybrid=hybrid, base_model=models["base"], profiles=toy_profiles()
    )
    assert no_pers.strategy_for("u_est").name == NON_PERSONALIZED
    nothing = PersonalizedRanker(ranker_cfg, hybrid=hybrid, profiles=toy_profiles())
    assert nothing.strategy_for("u_est").name == HYBRID_RRF


def test_search_reranks_and_keeps_retrieval_provenance(ranker_cfg, hybrid, models) -> None:
    ranker = PersonalizedRanker(
        ranker_cfg,
        hybrid=hybrid,
        base_model=models["base"],
        personalized_model=models["personalized"],
        profiles=toy_profiles(),
    )
    resp = ranker.search("usb c cable fast charging", "us", user_id="u_est", top_k=5)
    assert resp.strategy == PERSONALIZED and resp.user_segment == "established"
    assert resp.results and resp.candidates >= len(resp.results)
    scores = [r.ranking_score for r in resp.results]
    assert scores == sorted(scores, reverse=True)
    phase4 = hybrid.search("usb c cable fast charging", "us", top_k=resp.candidates)
    by_id = {r.product_id: r for r in phase4.results}
    for r in resp.results:
        assert r.rrf_rank == by_id[r.product_id].rank
        assert r.rrf_score == pytest.approx(by_id[r.product_id].rrf_score)
        assert r.sources == by_id[r.product_id].sources
    cold = ranker.search("usb c cable fast charging", "us", user_id=None, top_k=5)
    assert cold.strategy == NON_PERSONALIZED and cold.user_history_interactions == 0


def test_search_falls_back_to_hybrid_order_when_ranking_fails(ranker_cfg, hybrid, models) -> None:
    class Broken(RankerModel):
        def predict(self, features):
            raise RuntimeError("boom")

    broken = Broken(models["base"].booster, models["base"].feature_names, "base", {})
    ranker = PersonalizedRanker(
        ranker_cfg, hybrid=hybrid, base_model=broken, profiles=toy_profiles()
    )
    resp = ranker.search("wireless headphones", "us", user_id="new_user", top_k=4)
    assert resp.strategy == HYBRID_RRF and "RuntimeError" in resp.fallback_reason
    assert [r.rrf_rank for r in resp.results] == list(range(1, len(resp.results) + 1))
    assert all(r.ranking_score is None for r in resp.results)
    none = PersonalizedRanker(ranker_cfg, hybrid=hybrid).search(
        "wireless headphones", "us", top_k=3
    )
    assert none.strategy == HYBRID_RRF
    assert [r.rrf_rank for r in none.results] == [1, 2, 3][: len(none.results)]


def test_offline_and_online_features_are_identical(ranker_cfg, hybrid) -> None:
    text = "sony wireless headphones"
    offline = build_candidate_set(
        hybrid, "validation", "us", pd.DataFrame({"query_id": [77], "query": [text]})
    )
    structured = hybrid.processor.process(text, "us")
    lists = hybrid.candidate_lists(structured, "us").lists
    fused = fuse_lists(ranker_cfg, lists)
    tok = ranker_cfg.retrieval.tokenization
    cand = pd.DataFrame(candidate_rows(77, fused))
    query = pd.DataFrame([query_record(77, structured, lists, tok)])
    index = hybrid.bm25.index("us")
    prods = product_records(index.docs, index.scorer.doc_len, cand["product_id"], tok)
    builder = RankingFeatureBuilder("base")
    online = builder.build("us", cand, query, prods)
    off = builder.build("us", offline.candidates, offline.queries, offline.products)
    pd.testing.assert_frame_equal(
        online.reset_index(drop=True), off.reset_index(drop=True), rtol=1e-5
    )


# --------------------------------------------------------------------------- #
# Evaluation (validation only), A/B simulation, tracking
# --------------------------------------------------------------------------- #
def test_ranking_metrics() -> None:
    m = ranking_metrics(["a", "b", "c"], {"a": 0.0, "b": 1.0, "c": 0.1}, {"b"})
    assert m["mrr@10"] == 0.5 and m["recall@10"] == 1.0 and m["hit_rate@10"] == 1.0
    assert set(m) == {"ndcg@10", "mrr@10", "recall@10", "hit_rate@10"}
    assert m["ndcg@10"] == pytest.approx((1 / np.log2(3) + 0.1 / 2) / (1 + 0.1 / np.log2(3)))
    assert ranking_metrics(["a"], {"a": 0.0}, set())["ndcg@10"] is None


def test_evaluate_locale_compares_identical_candidate_sets(config: AppConfig, models) -> None:
    cs = toy_set()
    labels = {1: {"P1": "E", "P2": "E", "P3": "I"}, 2: {"P4": "E", "P3": "S"}}
    sessions = {1: "u_est", 2: "cold_user"}
    latent = {"u_est": frozenset({"sony"}), "cold_user": frozenset({"jbl"})}
    brands = {"P1": "anker", "P2": "sony", "P3": None, "P4": "jbl", "NEW": "anker"}
    res = evaluate_locale(
        config,
        cs,
        labels,
        sessions,
        latent,
        brands,
        toy_profiles(),
        models["base"],
        models["personalized"],
    )
    assert res["evaluated_queries"] == 2 and res["candidates"] == 6
    assert res["sessions_by_segment"] == {"cold": 1, "sparse": 0, "established": 1}
    assert res["personalised_policy_queries"] == 1
    for ls in ("esci", "simulated_preference"):
        block = res["label_sets"][ls]
        assert set(block["overall"]) == set(SYSTEMS)
        assert all(block["overall"][s]["queries"] == 2 for s in SYSTEMS)
    esci = res["label_sets"]["esci"]["by_segment"]
    sim = res["label_sets"]["simulated_preference"]["by_segment"]
    # q1 (established user): RRF order P1, P2, P3, NEW puts both E items first
    assert esci["hybrid_rrf"]["established"]["ndcg@10"] == pytest.approx(1.0)
    # the simulated target doubles P2 (sony = latent brand): RRF is no longer ideal
    assert sim["hybrid_rrf"]["established"]["ndcg@10"] < 1.0
    # q2 (cold user): the deployed policy uses model A, so both systems agree
    assert esci["xgb_personalized"]["cold"] == esci["xgb_base"]["cold"]
    assert "candidate_share_new" in res["new_products"]
    lat = reranking_latency(cs, sessions, toy_profiles(), models, n_queries=2, seed=1)
    assert set(lat) == {"base", "personalized"} and lat["base"]["queries"] == 2


def _write_split_files(tmp_path: Path) -> tuple[Path, Path]:
    queries = pa.table(
        {
            "query_id": [1, 2, 3, 4],
            "query": ["a", "b", "c", "d"],
            "product_locale": ["us", "us", "us", "us"],
            "dataset_split": ["train", "validation", "test", "validation"],
        }
    )
    examples = pa.table(
        {
            "query_id": [1, 2, 3, 4],
            "product_id": ["A", "B", "C", "D"],
            "product_locale": ["us"] * 4,
            "esci_label": ["E", "E", "E", "S"],
            "dataset_split": ["train", "validation", "test", "validation"],
        }
    )
    qp, ep = tmp_path / "q.parquet", tmp_path / "e.parquet"
    pq.write_table(queries, qp)
    pq.write_table(examples, ep)
    return qp, ep


def test_only_train_and_validation_splits_are_readable(config: AppConfig, tmp_path: Path) -> None:
    qp, ep = _write_split_files(tmp_path)
    outputs = replace(config.data.outputs, esci_query_splits=qp, esci_examples=ep)
    cfg = replace(config, data=replace(config.data, outputs=outputs))
    assert split_queries(cfg, "validation", "us")["query_id"].tolist() == [2, 4]
    assert split_queries(cfg, "train", "us")["query_id"].tolist() == [1]
    assert load_labels(cfg, "validation", "us", [2, 3, 4]) == {2: {"B": "E"}, 4: {"D": "S"}}
    for split in ("test", "excluded"):
        with pytest.raises(ValueError):
            split_queries(cfg, split, "us")
        with pytest.raises(ValueError):
            load_labels(cfg, split, "us", [3])
    with pytest.raises(ValueError):
        toy_set("test")


def test_split_query_sampling_is_reproducible(config: AppConfig, tmp_path: Path) -> None:
    qp, ep = _write_split_files(tmp_path)
    outputs = replace(config.data.outputs, esci_query_splits=qp, esci_examples=ep)
    cfg = replace(config, data=replace(config.data, outputs=outputs))
    a = split_queries(cfg, "validation", "us", limit=1, seed=3)
    assert a.equals(split_queries(cfg, "validation", "us", limit=1, seed=3)) and len(a) == 1


def test_report_renders_from_evaluation_output(config: AppConfig, models) -> None:
    cs = toy_set()
    labels = {1: {"P1": "E"}, 2: {"P4": "E"}}
    res = evaluate_locale(
        config,
        cs,
        labels,
        {1: "u_est", 2: "x"},
        {"u_est": frozenset({"anker"})},
        {"P1": "anker"},
        toy_profiles(),
        models["base"],
        models["personalized"],
    )
    res["reranking_latency"] = {}
    meta = {k: models["base"].metadata.get(k) for k in ("params", "training")}
    meta["feature_importance_gain"] = models["base"].metadata["feature_importance_gain"]
    ev = {
        "generated_at": "now",
        "split": "validation",
        "notice": "SIMULATED",
        "candidate_depth": 100,
        "personalization": vars(config.personalization),
        "interactions": {"users": 1, "interactions": 2, "locales": {}},
        "models": {
            n: {**meta, "target": n, "feature_names": list(models[n].feature_names)}
            for n in ("base", "personalized")
        },
        "locales": {"us": res},
    }
    text = render_personalization_report(ev)
    assert "SIMULATED preference target" in text and "Real ESCI relevance labels" in text
    assert "Neither is evidence about real users" in text
    assert BINARY_NOTE in text and "only NDCG@10 uses the simulated gains" in text
    assert "**Deferred:**" in text and "was not run" not in text
    # legacy evaluation file (setting not recorded): inferred ON from the models
    assert "**ON** for this run (not recorded" in text
    assert "Amazon metadata categories (us" in text
    off = render_personalization_report({**ev, METADATA_CATEGORIES_KEY: False})
    assert "**OFF** for this run (recorded" in off
    assert "Amazon metadata categories (us" not in off


def test_stratified_training_sample_covers_query_lengths(config: AppConfig, tmp_path: Path) -> None:
    n = 300
    texts = [("x" * (1 + i % 30)) for i in range(n)]
    queries = pa.table(
        {
            "query_id": list(range(n)),
            "query": texts,
            "product_locale": ["us"] * n,
            "dataset_split": ["train"] * n,
        }
    )
    qp = tmp_path / "q.parquet"
    pq.write_table(queries, qp)
    cfg = replace(
        config,
        data=replace(config.data, outputs=replace(config.data.outputs, esci_query_splits=qp)),
    )
    a = split_queries(cfg, "train", "us", limit=60, seed=42)
    assert len(a) == 60 and a.equals(split_queries(cfg, "train", "us", limit=60, seed=42))
    assert a["query_id"].is_monotonic_increasing
    lengths = a["query"].str.len()
    assert (lengths <= 10).sum() == 20 and (lengths > 20).sum() == 20  # one third per tercile
    assert not a.equals(split_queries(cfg, "train", "us", limit=60, seed=7))


def test_candidate_cache_is_chunked_and_resumes(ranker_cfg, hybrid, monkeypatch) -> None:
    import shutil

    import src.ranking.candidates as cand

    cfg = replace(ranker_cfg, ranking=replace(ranker_cfg.ranking, candidate_chunk_queries=1))
    hybrid.config = cfg
    queries = pd.DataFrame({"query_id": [5, 6], "query": ["usb c cable", "wireless mouse"]})
    first = cand.load_or_build_candidates(hybrid, "validation", "us", queries)
    assert first.manifest["chunks"] == 2 and first.manifest["reused_chunks"] == 0
    assert sorted(first.queries["query_id"]) == [5, 6]

    def fail(*args, **kwargs):
        raise AssertionError("cached chunks must be reused")

    monkeypatch.setattr(cand, "build_candidate_set", fail)
    again = cand.load_or_build_candidates(hybrid, "validation", "us", queries)
    assert again.manifest["reused_chunks"] == 2
    pd.testing.assert_frame_equal(again.candidates, first.candidates)
    # an interrupted run: only the first chunk finished -> only the second is rebuilt
    shutil.rmtree(cand.candidates_dir(cfg, "validation", "us") / "chunk-00001")
    monkeypatch.undo()
    resumed = cand.load_or_build_candidates(hybrid, "validation", "us", queries)
    assert resumed.manifest["reused_chunks"] == 1
    pd.testing.assert_frame_equal(resumed.candidates, first.candidates)


def test_product_categories_follow_decision_a3(config: AppConfig, tmp_path: Path) -> None:
    from src.ranking.candidates import load_product_categories

    overlap = pa.table(
        {
            "product_id": ["A", "B", "C", "E"],
            "product_locale": ["us", "us", "us", "es"],
            "title_consistent": [True, False, True, True],
        }
    )
    meta = pa.table(
        {
            "parent_asin": ["A", "B", "C", "E"],
            "categories": [["Electronics", "Cables"], ["Electronics", "Mice"], None, ["X"]],
        }
    )
    pq.write_table(overlap, tmp_path / "overlap.parquet")
    pq.write_table(meta, tmp_path / "meta.parquet")
    outputs = replace(
        config.data.outputs,
        id_overlap=tmp_path / "overlap.parquet",
        amazon_metadata=tmp_path / "meta.parquet",
    )
    cfg = replace(
        config,
        data=replace(config.data, outputs=outputs),
        ranking=replace(config.ranking, dir=tmp_path / "ranking"),
    )
    # only title-consistent us matches with categories; B is not title-consistent
    assert load_product_categories(cfg, "us") == {"A": ("electronics", "cables")}
    assert load_product_categories(cfg, "es") == {}  # locale not allowed by A3
    assert (tmp_path / "ranking" / "categories" / "us.parquet").is_file()
    # the setting is respected: explicit stage setting first, else the project default
    project = cfg.experiments.metadata_enrichment
    for stage, default, expected in (
        (False, True, False),
        (True, False, True),
        (None, False, False),
        (None, True, True),
    ):
        c = replace(
            cfg,
            ranking=replace(cfg.ranking, use_metadata_categories=stage),
            experiments=replace(
                cfg.experiments, metadata_enrichment=replace(project, enabled=default)
            ),
        )
        assert metadata_categories_enabled(c) is expected
        got = load_product_categories(c, "us")
        assert got == ({"A": ("electronics", "cables")} if expected else {})


def test_models_record_and_check_the_metadata_category_setting(models) -> None:
    legacy = models["base"]
    assert METADATA_CATEGORIES_KEY not in legacy.metadata  # trained without the key
    check_metadata_categories(legacy, True)  # legacy models used the categories
    with pytest.raises(RankerModelError, match="metadata categories on"):
        check_metadata_categories(legacy, False)
    off = RankerModel(
        legacy.booster,
        legacy.feature_names,
        legacy.feature_set,
        {**legacy.metadata, METADATA_CATEGORIES_KEY: False},
    )
    check_metadata_categories(off, False)
    with pytest.raises(RankerModelError, match="metadata categories off"):
        check_metadata_categories(off, True)


def test_ranker_refuses_models_trained_with_another_metadata_setting(
    ranker_cfg, hybrid, models
) -> None:
    disabled = replace(
        ranker_cfg, ranking=replace(ranker_cfg.ranking, use_metadata_categories=False)
    )
    ranker = PersonalizedRanker(
        disabled,
        hybrid=hybrid,
        base_model=models["base"],
        personalized_model=models["personalized"],
        profiles=toy_profiles(),
    )
    assert ranker.base_model is None and ranker.personalized_model is None
    strategy = ranker.strategy_for("u_est")
    assert strategy.name == HYBRID_RRF and "metadata-category setting" in strategy.reason
    resp = ranker.search("usb c cable", locale="us", user_id="u_est")
    assert resp.strategy == HYBRID_RRF and all(p.ranking_score is None for p in resp.results)
