"""Retrieval metrics, aggregation and split safety."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.query import QueryProcessor
from src.retrieval.evaluation import (
    aggregate,
    check_split,
    evaluate_locale,
    hit_at_k,
    load_judgements,
    ndcg_at_k,
    precision_at_k,
    query_metrics,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.retrieval.index import build_index
from src.retrieval.search import BM25SearchEngine
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary
from tests.retrieval_fixtures import retrieval_config

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
RANKED = ["a", "b", "c", "d", "e"]


def test_recall_precision_mrr_hit() -> None:
    relevant = {"b", "e", "z"}
    assert recall_at_k(RANKED, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, relevant, 5) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, relevant, 5) == pytest.approx(2 / 5)
    assert precision_at_k(["b"], relevant, 5) == pytest.approx(1 / 5)  # K in the denominator
    assert reciprocal_rank_at_k(RANKED, relevant, 10) == pytest.approx(0.5)
    assert reciprocal_rank_at_k(RANKED, {"z"}, 10) == 0.0
    assert hit_at_k(RANKED, relevant, 1) == 0.0 and hit_at_k(RANKED, relevant, 2) == 1.0
    for fn in (recall_at_k, precision_at_k, reciprocal_rank_at_k, hit_at_k):
        assert fn(RANKED, set(), 5) is None  # undefined without relevant items


def test_ndcg_uses_graded_gains_and_judged_ideal() -> None:
    gains = {"a": GAINS["S"], "b": GAINS["E"], "x": GAINS["E"], "c": GAINS["I"]}
    dcg = 0.1 / math.log2(2) + 1.0 / math.log2(3)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 0.1 / math.log2(4)
    assert ndcg_at_k(RANKED, gains, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["b", "x", "a"], gains, 10) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, {"a": 0.0}, 10) is None  # no positive gain judged


def test_query_metrics_and_aggregation() -> None:
    labels = {"a": "I", "b": "E", "c": "S"}
    m = query_metrics(RANKED, labels, GAINS)
    assert m["recall@5"] == 1.0 and m["mrr@10"] == 0.5 and m["hit_rate@10"] == 1.0
    no_exact = query_metrics(RANKED, {"a": "S"}, GAINS)
    assert no_exact["recall@10"] is None and no_exact["ndcg@10"] is not None
    agg = aggregate([m, no_exact])
    assert agg["queries"] == 2 and agg["n_recall@10"] == 1 and agg["recall@10"] == 1.0
    assert agg["n_ndcg@10"] == 2


@pytest.mark.parametrize("split", ["test", "excluded"])
def test_official_test_split_is_refused(split: str) -> None:
    with pytest.raises(ValueError, match="not allowed"):
        check_split(split)
    assert check_split("validation") == "validation"


def _write_split_files(tmp_path: Path) -> tuple[Path, Path]:
    queries = pa.table(
        {
            "query_id": [1, 2, 3, 4],
            "query": ["usb cable", "sony wh-1000xm4", "nike", "secret"],
            "product_locale": ["us", "us", "es", "us"],
            "in_small_version": [True, False, False, False],
            "dataset_split": ["validation", "validation", "validation", "test"],
        }
    )
    examples = pa.table(
        {
            "query_id": [1, 1, 2, 3, 4],
            "product_id": ["U4", "U7", "U1", "E1", "U3"],
            "product_locale": ["us", "us", "us", "es", "us"],
            "esci_label": ["E", "I", "E", "E", "E"],
            "small_version": [True, True, False, False, False],
            "dataset_split": ["validation", "validation", "validation", "validation", "test"],
        }
    )
    qp, ep = tmp_path / "query_splits.parquet", tmp_path / "examples.parquet"
    pq.write_table(queries, qp)
    pq.write_table(examples, ep)
    return qp, ep


def test_judgements_and_locale_wise_evaluation(config: AppConfig, tmp_path: Path) -> None:
    cfg = retrieval_config(config, tmp_path)
    qp, ep = _write_split_files(tmp_path)
    cfg = replace(
        cfg,
        data=replace(
            cfg.data, outputs=replace(cfg.data.outputs, esci_query_splits=qp, esci_examples=ep)
        ),
    )
    queries, labels, small = load_judgements(cfg, "validation")
    assert set(queries["query_id"]) == {1, 2, 3} and 4 not in labels  # test rows never loaded
    assert small == {1: {"U4": "E", "U7": "I"}}
    with pytest.raises(ValueError):
        load_judgements(cfg, "test")

    for locale in ("us", "es"):
        build_index(cfg, locale)
    engine = BM25SearchEngine(cfg, processor=QueryProcessor(config.query, fixture_vocabulary()))
    us = evaluate_locale(engine, "us", queries, labels, small, GAINS)
    es = evaluate_locale(engine, "es", queries, labels, small, GAINS)
    assert us["queries"] == 2 and es["queries"] == 1
    assert us["metrics"]["original"]["full"]["recall@10"] == 1.0
    assert us["metrics"]["original"]["small"]["queries"] == 1
    assert es["metrics"]["merged"]["full"]["mrr@10"] == 1.0
    assert us["judged_products_in_index"] == us["judged_pairs"] == 3
