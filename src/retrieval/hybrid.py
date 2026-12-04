"""Hybrid retrieval: BM25 + semantic candidates fused with Reciprocal Rank Fusion.

Flow for one request::

    query text --(Phase 2)--> StructuredQuery
      bm25_original      BM25 top `hybrid.candidate_depth` for retrieval_query
      bm25_corrected     BM25 top depth for corrected_query_variant      (if any)
      semantic_original  E5/FAISS top depth for retrieval_query
      semantic_corrected E5/FAISS top depth for corrected_query_variant  (if any)
    --> reciprocal_rank_fusion(k = hybrid.rrf_k, weights = hybrid.source_weights)
    --> top_k HybridProduct (rank + raw score per source kept as provenance)

Every query variant is a separate list, so a candidate found only by the original
query is never dropped in favour of the corrected one (and vice versa). The Phase 3
BM25 scoring and the Phase 2 query processing are reused unchanged; only the
Phase 3 ``max_normalized`` variant merge is *not* used here — RRF replaces it.

:meth:`HybridSearchEngine.candidate_lists` exposes the per-source lists so a later
learning-to-rank stage can re-rank the fused pool with per-source features.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from src.query.processor import QueryProcessor
from src.query.schema import StructuredQuery
from src.retrieval.fusion import (
    BM25_CORRECTED,
    BM25_ORIGINAL,
    SEMANTIC_CORRECTED,
    SEMANTIC_ORIGINAL,
    FusedCandidate,
    RankedList,
    reciprocal_rank_fusion,
)
from src.retrieval.hybrid_results import HybridProduct, HybridSearchResponse, SourceRank
from src.retrieval.search import CORRECTED, ORIGINAL, BM25SearchEngine
from src.retrieval.semantic import SemanticSearchEngine, resolve_query
from src.utils.config import AppConfig

BM25_SOURCE = {ORIGINAL: BM25_ORIGINAL, CORRECTED: BM25_CORRECTED}
SEMANTIC_SOURCE = {ORIGINAL: SEMANTIC_ORIGINAL, CORRECTED: SEMANTIC_CORRECTED}


@dataclass
class CandidateLists:
    """Per-source ranked lists for one query plus bookkeeping and timings (ms)."""

    lists: dict[str, RankedList]
    applied_filters: dict[str, Any] = field(default_factory=dict)
    unsupported_filters: dict[str, str] = field(default_factory=dict)
    ignored_hints: dict[str, str] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)


class HybridSearchEngine:
    """BM25 + semantic retrieval with RRF; the two engines share one Phase 2 processor."""

    def __init__(
        self,
        config: AppConfig,
        *,
        bm25: BM25SearchEngine | None = None,
        semantic: SemanticSearchEngine | None = None,
        processor: QueryProcessor | None = None,
    ) -> None:
        self.config = config
        self.bm25 = bm25 or BM25SearchEngine(config, processor)
        self.semantic = semantic or SemanticSearchEngine(config, processor=processor)
        self._processor = processor

    @property
    def processor(self) -> QueryProcessor:
        """Phase 2 processor shared by both engines."""
        if self._processor is None:
            self._processor = self.bm25.processor
            self.semantic._processor = self._processor
        return self._processor

    # ------------------------------------------------------------------ #
    def candidate_lists(
        self, structured: StructuredQuery, locale: str, depth: int | None = None
    ) -> CandidateLists:
        """Ranked BM25 and semantic lists for every query variant (no fusion)."""
        depth = depth or self.config.hybrid.candidate_depth
        t0 = time.perf_counter()
        bm25_index = self.bm25.index(locale)
        bm25 = self.bm25.retrieve(structured, bm25_index, depth)
        lists: dict[str, RankedList] = {}
        texts = {ORIGINAL: structured.retrieval_query}
        if structured.corrected_query_variant:
            texts[CORRECTED] = structured.corrected_query_variant
        for variant, hits in bm25.hits.items():
            ids = bm25_index.docs["product_id"].take(hits.doc_ids).to_pylist()
            lists[BM25_SOURCE[variant]] = RankedList(
                BM25_SOURCE[variant], locale, ids, hits.scores.tolist(), texts[variant]
            )
        t1 = time.perf_counter()
        sem = self.semantic.retrieve(structured, locale, depth)
        sem_index = self.semantic.index(locale)
        for variant, hits in sem.hits.items():
            lists[SEMANTIC_SOURCE[variant]] = RankedList(
                SEMANTIC_SOURCE[variant],
                locale,
                sem_index.product_ids(hits.vector_ids),
                hits.scores.tolist(),
                hits.text,
            )
        t2 = time.perf_counter()
        applied = {**bm25.applied_filters}
        if "brand" in sem.applied_filters:
            applied["semantic_brand"] = sem.applied_filters["brand"]
        return CandidateLists(
            lists=lists,
            applied_filters=applied,
            unsupported_filters={**bm25.unsupported_filters, **sem.unsupported_filters},
            ignored_hints={**bm25.ignored_hints, **sem.ignored_hints},
            timing_ms={
                "bm25_retrieval": 1000 * (t1 - t0),
                "query_encoding": sem.encode_ms,
                "semantic_search": sem.search_ms,
                "semantic_total": 1000 * (t2 - t1),
            },
        )

    def fuse(self, lists: dict[str, RankedList], top_n: int | None = None) -> list[FusedCandidate]:
        """RRF over ``lists`` with the configured ``k``, weights and depth."""
        cfg = self.config.hybrid
        return reciprocal_rank_fusion(
            list(lists.values()),
            k=cfg.rrf_k,
            weights=cfg.source_weights,
            depth=cfg.candidate_depth,
            top_n=top_n,
        )

    def search(
        self, query: str | StructuredQuery, locale: str | None = None, top_k: int | None = None
    ) -> HybridSearchResponse:
        """Hybrid search for a raw query or a Phase 2 ``StructuredQuery``."""
        started = time.perf_counter()
        structured, loc = resolve_query(self.processor, query, locale)
        cfg = self.config.hybrid
        k = self.config.retrieval.default_top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k must be >= 1")
        parsed = time.perf_counter()
        candidates = self.candidate_lists(structured, loc, max(cfg.candidate_depth, k))
        retrieved = time.perf_counter()
        all_fused = self.fuse(candidates.lists)
        fused = all_fused[:k]
        fusion_done = time.perf_counter()
        results = self._products(fused, loc)
        done = time.perf_counter()
        timing = {name: round(v, 3) for name, v in candidates.timing_ms.items()}
        timing.update(
            query_processing=round(1000 * (parsed - started), 3),
            retrieval=round(1000 * (retrieved - parsed), 3),
            fusion=round(1000 * (fusion_done - retrieved), 3),
            lookup=round(1000 * (done - fusion_done), 3),
            total=round(1000 * (done - started), 3),
        )
        return HybridSearchResponse(
            original_query=structured.original_query,
            retrieval_query=structured.retrieval_query,
            corrected_query_variant=structured.corrected_query_variant,
            locale=loc,
            top_k=k,
            rrf_k=cfg.rrf_k,
            source_weights=dict(cfg.source_weights),
            candidate_depth=cfg.candidate_depth,
            candidates_per_source={s: len(lst.product_ids) for s, lst in candidates.lists.items()},
            fused_candidates=len(all_fused),
            applied_filters=candidates.applied_filters,
            unsupported_filters=candidates.unsupported_filters,
            ignored_hints=candidates.ignored_hints,
            results=results,
            timing_ms=timing,
            index_fingerprints={
                "bm25": self.bm25.index(loc).fingerprint,
                "semantic": self.semantic.index(loc).fingerprint,
            },
            structured_query=structured,
        )

    def _products(self, fused: list[FusedCandidate], locale: str) -> list[HybridProduct]:
        """Attach title/brand from the semantic id table (same catalogue documents)."""
        if not fused:
            return []
        ids = self.semantic.index(locale).ids
        wanted = pa.array([c.product_id for c in fused], type=pa.string())
        mask = pc.is_in(ids["product_id"], value_set=wanted)
        rows = {r["product_id"]: r for r in ids.filter(mask).to_pylist()}
        return [
            HybridProduct(
                rank=rank,
                product_id=c.product_id,
                product_locale=c.locale,
                title=rows.get(c.product_id, {}).get("title"),
                brand=rows.get(c.product_id, {}).get("brand"),
                rrf_score=round(c.rrf_score, 8),
                sources={
                    s: SourceRank(rank=h.rank, score=round(h.score, 6))
                    for s, h in sorted(c.sources.items())
                },
            )
            for rank, c in enumerate(fused, 1)
        ]


@lru_cache(maxsize=1)
def get_hybrid_engine() -> HybridSearchEngine:
    """Process-wide engine using the project configuration."""
    from src.utils.config import get_config

    return HybridSearchEngine(get_config())


def search_hybrid(
    query: str | StructuredQuery,
    locale: str | None = None,
    top_k: int | None = None,
    *,
    engine: HybridSearchEngine | None = None,
) -> HybridSearchResponse:
    """High-level hybrid (BM25 + semantic, RRF) search."""
    return (engine or get_hybrid_engine()).search(query, locale, top_k)
