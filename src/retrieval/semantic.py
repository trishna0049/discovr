"""Semantic (dense) product search on top of the Phase 2 structured query.

Flow for one request::

    query text --(Phase 2 process_query)--> StructuredQuery
      original variant : retrieval_query            (always searched unless empty)
      corrected variant: corrected_query_variant    (if present, different from the
                                                     original and semantic.search
                                                     .use_corrected_variant)
      each variant -> "query: <text>" -> E5 -> unit vector -> FAISS top `candidate_depth`

The variants are searched **separately** and keep their own scores. A standalone
semantic response merges them by the best cosine similarity (cosines of the same
model on unit vectors are directly comparable), ties broken by the original-query
cosine, then by vector id. The hybrid engine does not use this merge: it fuses each
variant's list by rank (:mod:`src.retrieval.fusion`).

Filters: the locale selects the index. With ``semantic.search.apply_brand_filter``
(off by default) the Phase 2 product-role brands restrict the FAISS search. Price is
never applied (the ESCI catalogue has no price field) and is reported in
``unsupported_filters``; the category is a soft hint and is reported in
``ignored_hints``.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from src.query.processor import QueryProcessor
from src.query.schema import StructuredQuery
from src.retrieval.embedding import TextEmbedder, load_embedder
from src.retrieval.hybrid_results import SemanticProduct, SemanticSearchResponse
from src.retrieval.semantic_index import SemanticIndex
from src.utils.config import AppConfig

ORIGINAL, CORRECTED, BOTH = "original", "corrected", "both"


@dataclass(frozen=True)
class SemanticHits:
    """Top candidates of one query variant (vector ids are rows of the locale index)."""

    variant: str
    text: str
    vector_ids: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class SemanticRetrieval:
    """Per-variant hits plus bookkeeping for one query."""

    hits: dict[str, SemanticHits]
    skipped: dict[str, str]
    applied_filters: dict[str, Any]
    unsupported_filters: dict[str, str]
    ignored_hints: dict[str, str]
    encode_ms: float
    search_ms: float


def query_variants(
    structured: StructuredQuery, use_corrected: bool
) -> tuple[dict[str, str], dict[str, str]]:
    """``({variant: text}, {variant: reason skipped})`` for a structured query."""
    variants: dict[str, str] = {}
    skipped: dict[str, str] = {}
    original = (structured.retrieval_query or "").strip()
    if _searchable(original):
        variants[ORIGINAL] = original
    else:
        skipped[ORIGINAL] = "empty retrieval query (no letters or digits)"
    corrected = (structured.corrected_query_variant or "").strip()
    if _searchable(corrected):
        if not use_corrected:
            skipped[CORRECTED] = "disabled by configuration"
        elif corrected == original:
            skipped[CORRECTED] = "identical to the original query"
        else:
            variants[CORRECTED] = corrected
    return variants, skipped


def _searchable(text: str) -> bool:
    """A query variant is encoded only if it has a letter or digit (any script)."""
    return any(ch.isalnum() for ch in text)


def filter_bookkeeping(
    structured: StructuredQuery, locale: str, apply_brand_filter: bool
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], list[str]]:
    """Applied/unsupported filters, ignored hints and the brand keys to filter on."""
    applied: dict[str, Any] = {"locale": locale}
    unsupported: dict[str, str] = {}
    ignored: dict[str, str] = {}
    brand_keys = [b.brand_key for b in structured.brands if b.role == "product"]
    if not (apply_brand_filter and brand_keys):
        brand_keys = []
    else:
        applied["brand"] = brand_keys
    if structured.price_operator is not None:
        unsupported["price"] = "the ESCI product catalogue has no price field"
    if "category" in structured.hints:
        ignored["category"] = "soft hint only; the ESCI catalogue has no category field"
    return applied, unsupported, ignored, brand_keys


def merge_semantic_variants(hits: dict[str, SemanticHits]) -> list[tuple[int, float, dict]]:
    """Merge per-variant hits by best cosine: ``[(vector_id, score, {variant: cos})]``."""
    per_doc: dict[int, dict[str, float]] = {}
    for variant, h in hits.items():
        for vid, score in zip(h.vector_ids.tolist(), h.scores.tolist(), strict=True):
            if vid >= 0:
                per_doc.setdefault(vid, {})[variant] = score
    merged = [(vid, max(scores.values()), scores) for vid, scores in per_doc.items()]
    merged.sort(key=lambda m: (-m[1], -m[2].get(ORIGINAL, -2.0), m[0]))
    return merged


class SemanticSearchEngine:
    """Dense search with an LRU cache of loaded locale indexes and a lazy encoder."""

    def __init__(
        self,
        config: AppConfig,
        *,
        embedder: TextEmbedder | None = None,
        processor: QueryProcessor | None = None,
        preloaded: dict[str, SemanticIndex] | None = None,
    ) -> None:
        self.config = config
        self._embedder = embedder
        self._processor = processor
        self._indexes: OrderedDict[str, SemanticIndex] = OrderedDict(preloaded or {})

    @property
    def embedder(self) -> TextEmbedder:
        """Query encoder (loads the configured model on first use)."""
        if self._embedder is None:
            self._embedder = load_embedder(self.config)
        return self._embedder

    @property
    def processor(self) -> QueryProcessor:
        """Phase 2 query processor (built lazily from the cached vocabulary)."""
        if self._processor is None:
            from src.query.vocabulary import load_or_build_vocabulary

            self._processor = QueryProcessor(
                self.config.query, load_or_build_vocabulary(self.config)
            )
        return self._processor

    def index(self, locale: str) -> SemanticIndex:
        """The loaded index for ``locale`` (loads on first use; LRU-evicts others)."""
        if locale not in self.config.retrieval.locales:
            raise ValueError(f"locale {locale!r} is not configured for retrieval")
        if locale in self._indexes:
            self._indexes.move_to_end(locale)
            return self._indexes[locale]
        index = SemanticIndex.load(self.config, locale)
        if index.dimension != self.embedder.dimension:
            raise ValueError(
                f"index {locale} has dimension {index.dimension}, encoder {self.embedder.dimension}"
            )
        self._indexes[locale] = index
        while len(self._indexes) > self.config.semantic.max_cached_indexes:
            self._indexes.popitem(last=False)
        return index

    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        structured: StructuredQuery,
        locale: str,
        depth: int,
        *,
        vectors: dict[str, np.ndarray] | None = None,
    ) -> SemanticRetrieval:
        """Search each query variant separately (``vectors`` may hold precomputed ones)."""
        cfg = self.config.semantic
        index = self.index(locale)
        variants, skipped = query_variants(structured, cfg.use_corrected_variant)
        applied, unsupported, ignored, brand_keys = filter_bookkeeping(
            structured, locale, cfg.apply_brand_filter
        )
        allowed = index.brand_ids(brand_keys) if brand_keys else None
        t0 = time.perf_counter()
        names = list(variants)
        if vectors is None:
            encoded = self.embedder.encode_queries([variants[n] for n in names])
            vectors = {n: encoded[i : i + 1] for i, n in enumerate(names)}
        t1 = time.perf_counter()
        hits: dict[str, SemanticHits] = {}
        if names:
            batch = np.vstack([vectors[n] for n in names])
            scores, ids = index.search(batch, depth, allowed_ids=allowed)
            for i, name in enumerate(names):
                keep = ids[i] >= 0
                hits[name] = SemanticHits(name, variants[name], ids[i][keep], scores[i][keep])
        t2 = time.perf_counter()
        return SemanticRetrieval(
            hits, skipped, applied, unsupported, ignored, 1000 * (t1 - t0), 1000 * (t2 - t1)
        )

    def search(
        self, query: str | StructuredQuery, locale: str | None = None, top_k: int | None = None
    ) -> SemanticSearchResponse:
        """Semantic search for a raw query or a Phase 2 ``StructuredQuery``."""
        started = time.perf_counter()
        structured, loc = resolve_query(self.processor, query, locale)
        k = self.config.retrieval.default_top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k must be >= 1")
        parsed = time.perf_counter()
        index = self.index(loc)
        loaded = time.perf_counter()
        retrieval = self.retrieve(structured, loc, max(k, self.config.semantic.candidate_depth))
        merged = merge_semantic_variants(retrieval.hits)[:k]
        rows = index.ids.take(np.array([m[0] for m in merged], dtype=np.int64)).to_pylist()
        results = [
            SemanticProduct(
                rank=rank,
                product_id=row["product_id"],
                product_locale=loc,
                title=row["title"],
                brand=row["brand"],
                score=round(score, 6),
                original_query_score=_r(per.get(ORIGINAL)),
                corrected_query_score=_r(per.get(CORRECTED)),
                matched_query_variant=BOTH if len(per) > 1 else next(iter(per)),
                metadata={"vector_id": vid},
            )
            for rank, ((vid, score, per), row) in enumerate(zip(merged, rows, strict=True), 1)
        ]
        done = time.perf_counter()
        return SemanticSearchResponse(
            original_query=structured.original_query,
            retrieval_query=structured.retrieval_query,
            corrected_query_variant=structured.corrected_query_variant,
            locale=loc,
            top_k=k,
            searched_variants={h.variant: h.text for h in retrieval.hits.values()},
            skipped_variants=retrieval.skipped,
            applied_filters=retrieval.applied_filters,
            unsupported_filters=retrieval.unsupported_filters,
            ignored_hints=retrieval.ignored_hints,
            results=results,
            timing_ms={
                "query_processing": round(1000 * (parsed - started), 3),
                "index_load": round(1000 * (loaded - parsed), 3),
                "query_encoding": round(retrieval.encode_ms, 3),
                "faiss_search": round(retrieval.search_ms, 3),
                "total": round(1000 * (done - started), 3),
            },
            model=dict(index.manifest["model"]),
            index_type=index.index_type,
            index_fingerprint=index.fingerprint,
            structured_query=structured,
        )

    search_text = search


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def resolve_query(
    processor: QueryProcessor, query: str | StructuredQuery, locale: str | None
) -> tuple[StructuredQuery, str]:
    """Structured query + locale, with the same rules as the BM25 engine."""
    structured = query if isinstance(query, StructuredQuery) else processor.process(query, locale)
    loc = locale or structured.locale
    if loc is None:
        raise ValueError("a locale is required (pass locale= or a StructuredQuery with one)")
    if structured.locale is not None and locale is not None and structured.locale != locale:
        raise ValueError(
            f"locale {locale!r} does not match the structured query's {structured.locale!r}"
        )
    return structured, loc


@lru_cache(maxsize=1)
def get_semantic_engine() -> SemanticSearchEngine:
    """Process-wide engine using the project configuration."""
    from src.utils.config import get_config

    return SemanticSearchEngine(get_config())


def search_semantic(
    query: str | StructuredQuery,
    locale: str | None = None,
    top_k: int | None = None,
    *,
    engine: SemanticSearchEngine | None = None,
) -> SemanticSearchResponse:
    """High-level semantic search for a raw query or a Phase 2 ``StructuredQuery``."""
    return (engine or get_semantic_engine()).search(query, locale, top_k)


def load_semantic_index(config: AppConfig, locale: str) -> SemanticIndex:
    """Load and validate a locale's semantic index (no re-encoding)."""
    return SemanticIndex.load(config, locale)
