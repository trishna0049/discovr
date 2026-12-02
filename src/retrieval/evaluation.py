"""Offline evaluation of BM25 retrieval against ESCI relevance judgements.

Metric definitions (per query; averaged over the queries for which they are defined):

* relevant set R = judged products labelled **E** (Exact). Queries with no E are
  excluded from Recall / Precision / MRR / Hit (counted separately).
* ``Recall@K``    = |R ∩ top-K| / |R|
* ``Precision@K`` = |R ∩ top-K| / K   (K in the denominator even if fewer results)
* ``MRR@K``       = 1 / rank of the first E within the top K, else 0
* ``HitRate@K``   = 1 if any E is in the top K, else 0
* ``NDCG@K``      = DCG@K / IDCG@K with graded gains from ``preprocessing.relevance_gains``
  (E 1.0, S 0.1, C 0.01, I 0.0), ``DCG = Σ gain_i / log2(i + 1)``; IDCG uses the
  query's own judged labels sorted by gain. Queries whose judged gains are all 0 are
  excluded.

Unjudged retrieved products get gain 0. ESCI judges only ~20 products per query
while BM25 searches the whole locale catalogue, so unjudged relevant products are
counted as misses: absolute values are **lower bounds** and are most useful for
comparing systems on the same judgements.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

RELEVANT_LABEL = "E"
METRIC_KS = (5, 10, 20)


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Share of relevant items found in the top ``k`` (``None`` if no relevant item)."""
    if not relevant:
        return None
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Relevant items in the top ``k`` divided by ``k`` (``None`` if no relevant item)."""
    if not relevant:
        return None
    return len(relevant.intersection(ranked[:k])) / k


def reciprocal_rank_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    """1 / rank of the first relevant item within the top ``k`` (0 if none)."""
    if not relevant:
        return None
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    """1.0 if any relevant item is in the top ``k`` else 0.0."""
    if not relevant:
        return None
    return 1.0 if relevant.intersection(ranked[:k]) else 0.0


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float | None:
    """Normalised DCG with graded gains (``None`` if the ideal DCG is 0)."""
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg == 0:
        return None
    dcg = sum(gains.get(item, 0.0) / math.log2(i + 2) for i, item in enumerate(ranked[:k]))
    return dcg / idcg


def query_metrics(
    ranked: Sequence[str],
    labels: Mapping[str, str],
    relevance_gains: Mapping[str, float],
    ks: Sequence[int] = METRIC_KS,
    pool_k: int = 100,
) -> dict[str, float | None]:
    """All metrics for one query (``labels``: product_id -> ESCI label)."""
    relevant = {p for p, label in labels.items() if label == RELEVANT_LABEL}
    gains = {p: relevance_gains[label] for p, label in labels.items()}
    out: dict[str, float | None] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
    out["mrr@10"] = reciprocal_rank_at_k(ranked, relevant, 10)
    out["hit_rate@10"] = hit_at_k(ranked, relevant, 10)
    out["ndcg@10"] = ndcg_at_k(ranked, gains, 10)
    out[f"recall@{pool_k}"] = recall_at_k(ranked, relevant, pool_k)
    return out


def aggregate(per_query: Sequence[Mapping[str, float | None]]) -> dict[str, Any]:
    """Mean of each metric over queries where it is defined, with counts."""
    out: dict[str, Any] = {"queries": len(per_query)}
    if not per_query:
        return out
    for name in per_query[0]:
        values = [m[name] for m in per_query if m[name] is not None]
        out[name] = round(float(np.mean(values)), 4) if values else None
        out[f"n_{name}"] = len(values)
    return out


# --------------------------------------------------------------------------- #
# Evaluation runner (validation split only)
# --------------------------------------------------------------------------- #
FORBIDDEN_SPLITS = frozenset({"test", "excluded"})


def check_split(split: str) -> str:
    """Refuse splits that must not be used for development evaluation."""
    if split in FORBIDDEN_SPLITS:
        raise ValueError(f"evaluation on the {split!r} split is not allowed in development")
    return split


def load_judgements(config: Any, split: str = "validation") -> tuple[Any, dict, dict]:
    """Queries and labels of ``split`` (default validation; never test).

    Returns ``(queries, labels, small_labels)`` where ``labels[qid]`` maps product_id to
    ESCI label and ``small_labels`` holds only the small-version judgements.
    """
    import pyarrow.parquet as pq

    check_split(split)
    outputs = config.data.outputs
    queries = pq.read_table(
        outputs.esci_query_splits,
        columns=["query_id", "query", "product_locale", "in_small_version"],
        filters=[("dataset_split", "=", split)],
    ).to_pandas()
    examples = pq.read_table(
        outputs.esci_examples,
        columns=["query_id", "product_id", "esci_label", "small_version"],
        filters=[("dataset_split", "=", split)],
    ).to_pandas()
    labels: dict[int, dict[str, str]] = {}
    small: dict[int, dict[str, str]] = {}
    for qid, pid, label, is_small in zip(
        examples["query_id"],
        examples["product_id"],
        examples["esci_label"],
        examples["small_version"],
        strict=True,
    ):
        labels.setdefault(int(qid), {})[pid] = label
        if is_small:
            small.setdefault(int(qid), {})[pid] = label
    return queries, labels, small


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(values)
    return {
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(arr.max()), 3),
    }


def evaluate_locale(
    engine: Any,
    locale: str,
    queries: Any,
    labels: dict,
    small_labels: dict,
    relevance_gains: Mapping[str, float],
    depth: int = 100,
) -> dict[str, Any]:
    """Evaluate one locale; returns aggregated metrics per mode and subset."""
    import time

    from src.retrieval.search import CORRECTED, ORIGINAL, merge_variants

    cfg = engine.config.retrieval
    index = engine.index(locale)
    product_ids = np.asarray(index.docs["product_id"].to_pylist(), dtype=object)
    indexed = set(product_ids.tolist())
    local = queries[queries["product_locale"] == locale]
    per_mode: dict[str, dict[str, list]] = {
        m: {"full": [], "small": []} for m in ("original", "corrected_only", "merged")
    }
    with_variant: dict[str, list] = {"original": [], "corrected_only": [], "merged": []}
    zero = {"original": 0, "merged": 0}
    timings: dict[str, list[float]] = {"query_processing_ms": [], "retrieval_ms": []}
    judged_pairs = judged_indexed = 0
    variant_queries = 0
    examples_out: list[dict[str, Any]] = []
    for qid, text in zip(local["query_id"], local["query"], strict=True):
        qid = int(qid)
        t0 = time.perf_counter()
        structured = engine.processor.process(text, locale)
        t1 = time.perf_counter()
        retrieval = engine.retrieve(structured, index, depth)
        hits = retrieval.hits
        orig = merge_variants({ORIGINAL: hits[ORIGINAL]}, "original_only", 1.0)
        merged = merge_variants(hits, cfg.search.merge_policy, cfg.search.corrected_weight)
        t2 = time.perf_counter()
        timings["query_processing_ms"].append(1000 * (t1 - t0))
        timings["retrieval_ms"].append(1000 * (t2 - t1))
        ranked = {
            "original": [product_ids[h.doc_id] for h in orig],
            "merged": [product_ids[h.doc_id] for h in merged],
        }
        zero["original"] += not ranked["original"]
        zero["merged"] += not ranked["merged"]
        query_labels = labels.get(qid, {})
        judged_pairs += len(query_labels)
        judged_indexed += sum(p in indexed for p in query_labels)
        for mode in ("original", "merged"):
            per_mode[mode]["full"].append(
                query_metrics(ranked[mode], query_labels, relevance_gains)
            )
            if qid in small_labels:
                per_mode[mode]["small"].append(
                    query_metrics(ranked[mode], small_labels[qid], relevance_gains)
                )
        if CORRECTED in hits:
            variant_queries += 1
            corr = merge_variants({ORIGINAL: hits[CORRECTED]}, "original_only", 1.0)
            ranked["corrected_only"] = [product_ids[h.doc_id] for h in corr]
            metrics = query_metrics(ranked["corrected_only"], query_labels, relevance_gains)
            per_mode["corrected_only"]["full"].append(metrics)
            if qid in small_labels:
                per_mode["corrected_only"]["small"].append(
                    query_metrics(ranked["corrected_only"], small_labels[qid], relevance_gains)
                )
            for mode in ("original", "corrected_only", "merged"):
                with_variant[mode].append(
                    query_metrics(ranked[mode], query_labels, relevance_gains)
                )
        if len(examples_out) < 3 and query_labels:
            examples_out.append(
                {
                    "query": text,
                    "retrieval_query": structured.retrieval_query,
                    "corrected_query_variant": structured.corrected_query_variant,
                    "top5": [
                        {
                            "product_id": product_ids[h.doc_id],
                            "label": query_labels.get(product_ids[h.doc_id], "unjudged"),
                            "title": index.docs["title"][h.doc_id].as_py(),
                        }
                        for h in merged[:5]
                    ],
                }
            )
    return {
        "locale": locale,
        "queries": len(local),
        "queries_with_corrected_variant": variant_queries,
        "zero_result_queries": zero,
        "judged_pairs": judged_pairs,
        "judged_products_in_index": judged_indexed,
        "metrics": {
            m: {s: aggregate(v) for s, v in subsets.items()} for m, subsets in per_mode.items()
        },
        "with_variant_subset": {m: aggregate(v) for m, v in with_variant.items()},
        "latency_ms": {name: _percentiles(v) for name, v in timings.items()},
        "examples": examples_out,
    }
