"""Validation evaluation of BM25 vs semantic vs hybrid (RRF) retrieval.

Every query is processed once by Phase 2, and its candidate lists are collected once:
BM25 per variant at ``hybrid.candidate_depth`` (plus the Phase 3 merged BM25 ranking),
semantic per variant at the deepest semantic depth of the ablation (default 200).
All systems and ablations are then computed from these cached lists, so nothing is
re-encoded or re-indexed per ablation.

Systems (ranked lists cut to ``hybrid.output_depth``):

* ``bm25`` — the Phase 3 default system (both variants, ``max_normalized`` merge);
* ``semantic`` — dense retrieval, variants merged by best cosine;
* ``hybrid`` — RRF over the BM25 and semantic lists of the original and corrected
  queries, equal weights;
* ``*_original`` — the same using the original query only.

Metrics are those of :mod:`src.retrieval.evaluation` (relevant = E, graded NDCG gains)
plus NDCG@5. Unjudged products count as non-relevant (lower bounds). Ablation
settings are reported side by side; none is selected as a winner on validation.
Only the validation split is read (:func:`check_split` refuses ``test``).
"""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.retrieval.evaluation import _percentiles, aggregate, ndcg_at_k, query_metrics
from src.retrieval.fusion import (
    BM25_CORRECTED,
    BM25_ORIGINAL,
    SEMANTIC_CORRECTED,
    SEMANTIC_ORIGINAL,
    RankedList,
    reciprocal_rank_fusion,
)
from src.retrieval.search import CORRECTED, ORIGINAL, merge_variants
from src.retrieval.semantic import query_variants
from src.retrieval.semantic_index import index_from_embeddings, search_index
from src.utils.logger import get_logger
from src.utils.memory import peak_memory_mb

logger = get_logger(__name__)

MAIN_SYSTEMS = ("bm25", "semantic", "hybrid")
RRF_KS = (10, 30, 60, 100)
SEMANTIC_DEPTHS = (20, 50, 100, 200)
REPORT_METRICS = (
    "ndcg@5",
    "ndcg@10",
    "recall@5",
    "recall@10",
    "recall@20",
    "recall@100",
    "precision@5",
    "precision@10",
    "mrr@10",
    "hit_rate@10",
)


def eval_metrics(
    ranked: Sequence[str], labels: Mapping[str, str], gains: Mapping[str, float]
) -> dict[str, float | None]:
    """Phase 3 metrics plus NDCG@5 for one query."""
    out = query_metrics(ranked, labels, gains)
    out["ndcg@5"] = ndcg_at_k(ranked, {p: gains[label] for p, label in labels.items()}, 5)
    return out


@dataclass
class QueryLists:
    """Cached candidate lists of one validation query."""

    qid: int
    text: str
    retrieval_query: str
    corrected: str | None
    bm25: dict[str, RankedList] = field(default_factory=dict)
    bm25_merged: list[str] = field(default_factory=list)
    semantic: dict[str, RankedList] = field(default_factory=dict)
    semantic_alt: dict[str, RankedList] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# System construction from cached lists
# --------------------------------------------------------------------------- #
def _cut(lst: RankedList, depth: int) -> RankedList:
    return RankedList(
        lst.source, lst.locale, lst.product_ids[:depth], lst.scores[:depth], lst.query_text
    )


def semantic_merge(lists: Mapping[str, RankedList], depth: int) -> list[str]:
    """Best-cosine merge of semantic variant lists (as the standalone semantic engine)."""
    best: dict[str, tuple[float, float]] = {}
    for name, lst in lists.items():
        for pid, score in zip(lst.product_ids[:depth], lst.scores[:depth], strict=True):
            prev = best.get(pid, (-2.0, -2.0))
            orig = score if name == SEMANTIC_ORIGINAL else prev[1]
            best[pid] = (max(prev[0], score), orig)
    return [p for p, _ in sorted(best.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))]


def rrf_ids(
    lists: Sequence[RankedList],
    k: float,
    weights: Mapping[str, float],
    out_depth: int,
) -> list[str]:
    """Product ids of the RRF fusion of ``lists`` (already cut to their depths)."""
    fused = reciprocal_rank_fusion(lists, k=k, weights=weights, top_n=out_depth)
    return [c.product_id for c in fused]


def build_systems(
    q: QueryLists,
    *,
    rrf_k: float,
    weights: Mapping[str, float],
    bm25_depth: int,
    semantic_depth: int,
    out_depth: int,
    ablations: bool,
) -> dict[str, list[str]]:
    """All ranked lists evaluated for one query."""
    bm = {s: _cut(lst, bm25_depth) for s, lst in q.bm25.items()}
    se = {s: _cut(lst, semantic_depth) for s, lst in q.semantic.items()}
    sem_o = {s: v for s, v in se.items() if s == SEMANTIC_ORIGINAL}
    systems: dict[str, list[str]] = {
        "bm25": q.bm25_merged[:out_depth],
        "bm25_original": list(bm[BM25_ORIGINAL].product_ids) if BM25_ORIGINAL in bm else [],
        "semantic": semantic_merge(se, semantic_depth)[:out_depth],
        "semantic_original": semantic_merge(sem_o, semantic_depth)[:out_depth],
        "hybrid": rrf_ids([*bm.values(), *se.values()], rrf_k, weights, out_depth),
        "hybrid_original": rrf_ids(
            [v for s, v in {**bm, **se}.items() if s in (BM25_ORIGINAL, SEMANTIC_ORIGINAL)],
            rrf_k,
            weights,
            out_depth,
        ),
    }
    if BM25_CORRECTED in bm or SEMANTIC_CORRECTED in se:
        corr = [v for s, v in {**bm, **se}.items() if s in (BM25_CORRECTED, SEMANTIC_CORRECTED)]
        systems["bm25_corrected_only"] = (
            list(bm[BM25_CORRECTED].product_ids) if BM25_CORRECTED in bm else []
        )
        systems["semantic_corrected_only"] = (
            semantic_merge({SEMANTIC_CORRECTED: se[SEMANTIC_CORRECTED]}, semantic_depth)[:out_depth]
            if SEMANTIC_CORRECTED in se
            else []
        )
        systems["hybrid_corrected_only"] = rrf_ids(corr, rrf_k, weights, out_depth)
    if not ablations:
        return systems
    for k in RRF_KS:
        systems[f"hybrid_rrf_k{k}"] = rrf_ids([*bm.values(), *se.values()], k, weights, out_depth)
    full_sem = q.semantic
    for d in SEMANTIC_DEPTHS:
        cut = [_cut(v, d) for v in full_sem.values()]
        systems[f"hybrid_semantic_depth{d}"] = rrf_ids(
            [*bm.values(), *cut], rrf_k, weights, out_depth
        )
    if q.semantic_alt:
        alt = {s: _cut(v, semantic_depth) for s, v in q.semantic_alt.items()}
        systems["semantic_alt_index"] = semantic_merge(alt, semantic_depth)[:out_depth]
        systems["hybrid_alt_index"] = rrf_ids(
            [*bm.values(), *alt.values()], rrf_k, weights, out_depth
        )
    return systems


# --------------------------------------------------------------------------- #
# Exact search over the stored embeddings (for the approximate-index ablation)
# --------------------------------------------------------------------------- #
def exact_search(
    embeddings: np.ndarray, queries: np.ndarray, k: int, doc_chunk: int = 200_000
) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force float32 inner-product top-``k`` over (memory-mapped) embeddings.

    Ties are broken by vector id, like :func:`search_index`.
    """
    nq = queries.shape[0]
    best_s = np.full((nq, 0), -np.inf, np.float32)
    best_i = np.zeros((nq, 0), np.int64)
    for start in range(0, embeddings.shape[0], doc_chunk):
        block = np.asarray(embeddings[start : start + doc_chunk], dtype=np.float32)
        scores = queries @ block.T
        kk = min(k, scores.shape[1])
        part = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
        part_s = np.take_along_axis(scores, part, axis=1)
        best_s = np.concatenate([best_s, part_s], axis=1)
        best_i = np.concatenate([best_i, part + start], axis=1)
        order = np.lexsort((best_i, -best_s), axis=1)[:, :k]
        best_s = np.take_along_axis(best_s, order, axis=1)
        best_i = np.take_along_axis(best_i, order, axis=1)
    return best_s, best_i


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def _interned(ids: list[str]) -> list[str]:
    """Share one string object per product id across all cached lists (memory)."""
    return [sys.intern(p) for p in ids]


def collect_lists(
    engine: Any,
    locale: str,
    queries: Any,
    *,
    bm25_depth: int,
    semantic_depth: int,
    alt_index: str | None = None,
    batch_size: int = 256,
) -> tuple[list[QueryLists], dict[str, Any]]:
    """Phase 2 + BM25 + semantic candidate lists for every query of ``locale``.

    ``alt_index``: ``"exact"`` (brute force over embeddings.npy), an index type such
    as ``"sq_fp16"`` built in memory from embeddings.npy, or ``None``.
    """
    cfg = engine.config
    bm25_index = engine.bm25.index(locale)
    sem_index = engine.semantic.index(locale)
    local = queries[queries["product_locale"] == locale]
    out: list[QueryLists] = []
    texts: list[tuple[int, str, str]] = []  # (query position, variant, text)
    timing: dict[str, float] = {"phase2_s": 0.0, "bm25_s": 0.0}
    for qid, text in zip(local["query_id"], local["query"], strict=True):
        t0 = time.perf_counter()
        structured = engine.processor.process(text, locale)
        t1 = time.perf_counter()
        retrieval = engine.bm25.retrieve(structured, bm25_index, bm25_depth)
        merged = merge_variants(
            retrieval.hits, cfg.retrieval.search.merge_policy, cfg.retrieval.search.corrected_weight
        )
        doc_col = bm25_index.docs["product_id"]
        q = QueryLists(
            int(qid), text, structured.retrieval_query, structured.corrected_query_variant
        )
        variant_text = {ORIGINAL: structured.retrieval_query}
        if structured.corrected_query_variant:
            variant_text[CORRECTED] = structured.corrected_query_variant
        for variant, hits in retrieval.hits.items():
            source = BM25_ORIGINAL if variant == ORIGINAL else BM25_CORRECTED
            q.bm25[source] = RankedList(
                source,
                locale,
                _interned(doc_col.take(hits.doc_ids).to_pylist()),
                hits.scores.astype(np.float32),
                variant_text[variant],
            )
        q.bm25_merged = _interned(
            doc_col.take(np.array([h.doc_id for h in merged], dtype=np.int64)).to_pylist()
        )
        t2 = time.perf_counter()
        timing["phase2_s"] += t1 - t0
        timing["bm25_s"] += t2 - t1
        variants, _ = query_variants(structured, cfg.semantic.use_corrected_variant)
        for variant, vtext in variants.items():
            texts.append((len(out), variant, vtext))
        out.append(q)

    # semantic: batched encoding + batched FAISS search
    t0 = time.perf_counter()
    vectors = engine.semantic.embedder.encode_queries([t for _, _, t in texts], batch_size=64)
    t1 = time.perf_counter()
    timing["encode_s"] = t1 - t0
    timing["encoded_texts"] = len(texts)
    alt = None
    if alt_index and alt_index != "exact":
        start = time.perf_counter()
        alt = index_from_embeddings(sem_index.embeddings(), alt_index)
        timing["alt_index_build_s"] = time.perf_counter() - start
    search_s = alt_s = 0.0
    for b in range(0, len(texts), batch_size):
        chunk = texts[b : b + batch_size]
        vec = vectors[b : b + batch_size]
        s0 = time.perf_counter()
        scores, ids = sem_index.search(vec, semantic_depth)
        s1 = time.perf_counter()
        search_s += s1 - s0
        alt_scores = alt_ids = None
        if alt_index == "exact":
            alt_scores, alt_ids = exact_search(sem_index.embeddings(), vec, semantic_depth)
        elif alt is not None:
            alt_scores, alt_ids = search_index(alt, vec, semantic_depth)
        alt_s += time.perf_counter() - s1
        for row, (pos, variant, vtext) in enumerate(chunk):
            source = SEMANTIC_ORIGINAL if variant == ORIGINAL else SEMANTIC_CORRECTED
            keep = ids[row] >= 0
            out[pos].semantic[source] = RankedList(
                source,
                locale,
                _interned(sem_index.product_ids(ids[row][keep])),
                scores[row][keep].copy(),
                vtext,
            )
            if alt_ids is not None and alt_scores is not None:
                keep = alt_ids[row] >= 0
                out[pos].semantic_alt[source] = RankedList(
                    source,
                    locale,
                    _interned(sem_index.product_ids(alt_ids[row][keep])),
                    alt_scores[row][keep].astype(np.float32),
                    vtext,
                )
    timing["faiss_search_s"] = search_s
    if alt_index:
        timing["alt_search_s"] = alt_s
        timing["alt_index"] = alt_index
    del alt
    gc.collect()
    return out, timing


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, resamples: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Mean of ``b - a`` with a 95% percentile bootstrap interval (paired by query)."""
    diff = np.asarray(b, float) - np.asarray(a, float)
    if diff.size == 0:
        return {"mean_diff": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(resamples, diff.size))].mean(axis=1)
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        "queries": int(diff.size),
    }


def score_locale(
    lists: list[QueryLists],
    labels: dict,
    small_labels: dict,
    gains: Mapping[str, float],
    *,
    rrf_k: float,
    weights: Mapping[str, float],
    bm25_depth: int,
    semantic_depth: int,
    out_depth: int,
    ablations: bool,
) -> dict[str, Any]:
    """Aggregate metrics of every system on the full and small judgements."""
    per_system: dict[str, dict[str, list]] = {}
    variant_subset: dict[str, list] = {}
    zero: dict[str, int] = {}
    overlap_bm25_sem: list[float] = []
    alt_overlap: list[float] = []
    top10_source: dict[str, int] = {"bm25_only": 0, "semantic_only": 0, "both": 0}
    judged_pairs = 0
    for q in lists:
        systems = build_systems(
            q,
            rrf_k=rrf_k,
            weights=weights,
            bm25_depth=bm25_depth,
            semantic_depth=semantic_depth,
            out_depth=out_depth,
            ablations=ablations,
        )
        query_labels = labels.get(q.qid, {})
        judged_pairs += len(query_labels)
        for name, ranked in systems.items():
            zero[name] = zero.get(name, 0) + (not ranked)
            m = eval_metrics(ranked, query_labels, gains)
            bucket = per_system.setdefault(name, {"full": [], "small": [], "qids": []})
            bucket["full"].append(m)
            bucket["qids"].append(q.qid)
            if q.qid in small_labels:
                bucket["small"].append(eval_metrics(ranked, small_labels[q.qid], gains))
        if "hybrid_corrected_only" in systems:
            for name in (
                "bm25_original",
                "bm25_corrected_only",
                "bm25",
                "semantic_original",
                "semantic_corrected_only",
                "semantic",
                "hybrid_original",
                "hybrid_corrected_only",
                "hybrid",
            ):
                variant_subset.setdefault(name, []).append(per_system[name]["full"][-1])
        b = set(systems["bm25"][:bm25_depth])
        s = set(systems["semantic"][:bm25_depth])
        if b or s:
            overlap_bm25_sem.append(len(b & s) / max(1, min(len(b), len(s))) if b and s else 0.0)
        bm_ids = {p for lst in q.bm25.values() for p in lst.product_ids[:bm25_depth]}
        sem_ids = {p for lst in q.semantic.values() for p in lst.product_ids[:semantic_depth]}
        for pid in systems["hybrid"][:10]:
            key = (
                "both"
                if pid in bm_ids and pid in sem_ids
                else ("bm25_only" if pid in bm_ids else "semantic_only")
            )
            top10_source[key] += 1
        if q.semantic_alt:
            a = q.semantic[SEMANTIC_ORIGINAL].product_ids[:100]
            c = q.semantic_alt[SEMANTIC_ORIGINAL].product_ids[:100]
            if a:
                alt_overlap.append(len(set(a) & set(c)) / len(a))
    results: dict[str, Any] = {
        "queries": len(lists),
        "queries_with_corrected_variant": sum(1 for q in lists if q.corrected),
        "judged_pairs": judged_pairs,
        "zero_result_queries": zero,
        "metrics": {
            name: {"full": aggregate(b["full"]), "small": aggregate(b["small"])}
            for name, b in per_system.items()
        },
        "with_variant_subset": {name: aggregate(v) for name, v in variant_subset.items()},
        "bm25_semantic_overlap_at_100": round(float(np.mean(overlap_bm25_sem)), 4)
        if overlap_bm25_sem
        else None,
        "hybrid_top10_provenance": top10_source,
    }
    if alt_overlap:
        results["alt_index_overlap_at_100"] = round(float(np.mean(alt_overlap)), 4)
    comparisons: dict[str, Any] = {}
    for metric in ("ndcg@10", "recall@100"):
        for base, other in (("bm25", "hybrid"), ("bm25", "semantic"), ("semantic", "hybrid")):
            pairs = [
                (x[metric], y[metric])
                for x, y in zip(per_system[base]["full"], per_system[other]["full"], strict=True)
                if x[metric] is not None and y[metric] is not None
            ]
            comparisons[f"{other}_minus_{base}:{metric}"] = paired_bootstrap(
                [p[0] for p in pairs], [p[1] for p in pairs]
            )
    results["paired_bootstrap"] = comparisons
    return results


def latency_sample(
    engine: Any, locale: str, texts: Sequence[str], warmup: int = 5
) -> dict[str, Any]:
    """Single-query end-to-end latency (warm indexes) for bm25, semantic and hybrid."""
    for text in texts[:warmup]:
        engine.search(text, locale)
    runs: dict[str, list[float]] = {}

    def record(name: str, value: float) -> None:
        runs.setdefault(name, []).append(value)

    for text in texts:
        r = engine.search(text, locale)
        for name, value in r.timing_ms.items():
            record(f"hybrid.{name}", value)
        t0 = time.perf_counter()
        engine.bm25.search(text, locale)
        record("bm25_only.total", 1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        engine.semantic.search(text, locale)
        record("semantic_only.total", 1000 * (time.perf_counter() - t0))
    return {"queries": len(texts), **{k: _percentiles(v) for k, v in sorted(runs.items())}}


def evaluate_hybrid_locale(
    engine: Any,
    locale: str,
    queries: Any,
    labels: dict,
    small_labels: dict,
    gains: Mapping[str, float],
    *,
    ablations: bool = True,
    alt_index: str | None = None,
    latency_queries: int = 200,
    seed: int = 42,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Collect lists, score all systems and measure latency for one locale."""
    hy = engine.config.hybrid
    sem_depth = max(SEMANTIC_DEPTHS) if ablations else hy.candidate_depth
    start = time.perf_counter()
    lists, timing = collect_lists(
        engine,
        locale,
        queries,
        bm25_depth=hy.candidate_depth,
        semantic_depth=sem_depth,
        alt_index=alt_index,
    )
    collected = time.perf_counter()
    if progress:
        progress(f"{locale}: collected lists for {len(lists)} queries")
    scored = score_locale(
        lists,
        labels,
        small_labels,
        gains,
        rrf_k=hy.rrf_k,
        weights=hy.source_weights,
        bm25_depth=hy.candidate_depth,
        semantic_depth=hy.candidate_depth,
        out_depth=hy.output_depth,
        ablations=ablations,
    )
    fusion_s = time.perf_counter() - collected
    n = max(1, len(lists))
    scored["batch_timing"] = {
        "phase2_ms_per_query": round(1000 * timing["phase2_s"] / n, 3),
        "bm25_ms_per_query": round(1000 * timing["bm25_s"] / n, 3),
        "query_encoding_ms_per_text_batched": round(
            1000 * timing["encode_s"] / max(1, timing["encoded_texts"]), 3
        ),
        "faiss_ms_per_text_batched": round(
            1000 * timing["faiss_search_s"] / max(1, timing["encoded_texts"]), 3
        ),
        "scoring_all_systems_s": round(fusion_s, 1),
        "collection_s": round(collected - start, 1),
        **(
            {
                "alt_index": timing["alt_index"],
                "alt_ms_per_text_batched": round(
                    1000 * timing["alt_search_s"] / max(1, timing["encoded_texts"]), 3
                ),
                "alt_index_build_s": round(timing.get("alt_index_build_s", 0.0), 1),
            }
            if "alt_index" in timing
            else {}
        ),
    }
    scored["examples"] = _examples(lists, labels, engine, locale)
    del lists
    gc.collect()
    if latency_queries:
        local = queries[queries["product_locale"] == locale]["query"].tolist()
        rng = np.random.default_rng(seed)
        sample = [local[i] for i in rng.choice(len(local), min(latency_queries, len(local)), False)]
        scored["latency_ms"] = latency_sample(engine, locale, sample)
    scored["process_peak_memory_mb"] = round(peak_memory_mb() or 0)
    return scored


def _examples(lists: list[QueryLists], labels: dict, engine: Any, locale: str) -> list[dict]:
    """Up to three judged queries where hybrid and BM25 top-5 differ (first in order)."""
    hy = engine.config.hybrid
    out = []
    ids = engine.semantic.index(locale).ids
    for q in lists:
        if len(out) >= 3:
            break
        query_labels = labels.get(q.qid, {})
        if not query_labels:
            continue
        systems = build_systems(
            q,
            rrf_k=hy.rrf_k,
            weights=hy.source_weights,
            bm25_depth=hy.candidate_depth,
            semantic_depth=hy.candidate_depth,
            out_depth=10,
            ablations=False,
        )
        if systems["hybrid"][:5] == systems["bm25"][:5]:
            continue
        wanted = set(systems["hybrid"][:5]) | set(systems["bm25"][:5])
        titles = {
            r["product_id"]: r["title"]
            for r in ids.filter(
                pc.is_in(ids["product_id"], value_set=pa.array(sorted(wanted), type=pa.string()))
            ).to_pylist()
        }
        out.append(
            {
                "query": q.text,
                "retrieval_query": q.retrieval_query,
                "corrected_query_variant": q.corrected,
                **{
                    f"{name}_top5": [
                        {
                            "product_id": p,
                            "label": query_labels.get(p, "unjudged"),
                            "title": titles.get(p),
                        }
                        for p in systems[name][:5]
                    ]
                    for name in ("bm25", "hybrid")
                },
            }
        )
    return out
