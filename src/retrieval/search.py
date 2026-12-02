"""BM25 query execution on top of the Phase 2 structured query.

Flow for one request::

    query text --(Phase 2 process_query)--> StructuredQuery
      original variant : retrieval_query                     (always searched)
      corrected variant: corrected_query_variant             (only if Phase 2 produced one
                                                              and search.use_corrected_variant)
      each variant -> retrieval tokens -> BM25 scores -> top `candidate_depth`
      merge (search.merge_policy) -> top_k RetrievedProduct

Candidate merging (``max_normalized``): raw BM25 scores of different query strings are
not comparable (they depend on query length and term rarity), so each variant's scores
are divided by that variant's best score (→ [0, 1]); a product's merged score is
``max(norm_original, corrected_weight * norm_corrected)``. Ties are broken by the raw
original-query score, then by document id, so results are deterministic. Products are
deduplicated by document (= one ``product_id`` within the locale index). This is *not*
Reciprocal Rank Fusion; lexical/semantic fusion belongs to Phase 4.

Filters: only the locale (index choice) and, if ``search.apply_brand_filter`` is on, the
Phase 2 *product-role* brand keys are applied. Price is not applied — the ESCI catalogue
has no price field — and is reported in ``unsupported_filters``. The category is a soft
Phase 2 hint and the catalogue has no category field, so it is reported in
``ignored_hints``; it never removes candidates.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.query.processor import QueryProcessor
from src.query.schema import StructuredQuery
from src.retrieval.bm25 import top_k as best_k
from src.retrieval.index import INDEX_FORMAT_VERSION, BM25Index
from src.retrieval.results import RetrievedProduct, SearchResponse
from src.retrieval.tokenization import analyze
from src.utils.config import AppConfig

ORIGINAL, CORRECTED, BOTH = "original", "corrected", "both"


@dataclass(frozen=True)
class VariantHits:
    """Top candidates of one query variant."""

    doc_ids: np.ndarray
    scores: np.ndarray
    matched_docs: int  # documents with a positive score
    unknown_terms: list[str]


@dataclass(frozen=True)
class Retrieval:
    """Per-variant hits plus filter bookkeeping for one query."""

    hits: dict[str, VariantHits]
    total_candidates: int  # union of matching documents over all variants
    applied_filters: dict[str, object]
    unsupported_filters: dict[str, str]
    ignored_hints: dict[str, str]


@dataclass(frozen=True)
class MergedHit:
    """One merged candidate before metadata lookup."""

    doc_id: int
    score: float
    bm25_score: float
    original: float | None
    corrected: float | None
    variant: str


class BM25SearchEngine:
    """Search engine with an LRU cache of loaded locale indexes."""

    def __init__(self, config: AppConfig, processor: QueryProcessor | None = None) -> None:
        self.config = config
        self._processor = processor
        self._indexes: OrderedDict[str, BM25Index] = OrderedDict()

    @property
    def processor(self) -> QueryProcessor:
        """Phase 2 query processor (built lazily from the cached vocabulary)."""
        if self._processor is None:
            from src.query.vocabulary import load_or_build_vocabulary

            self._processor = QueryProcessor(
                self.config.query, load_or_build_vocabulary(self.config)
            )
        return self._processor

    def index(self, locale: str) -> BM25Index:
        """The loaded index for ``locale`` (loads it on first use; LRU-evicts others)."""
        if locale not in self.config.retrieval.locales:
            raise ValueError(f"locale {locale!r} is not configured for retrieval")
        if locale in self._indexes:
            self._indexes.move_to_end(locale)
            return self._indexes[locale]
        index = BM25Index.load(self.config, locale)
        self._indexes[locale] = index
        while len(self._indexes) > self.config.retrieval.index.max_cached_indexes:
            self._indexes.popitem(last=False)
        return index

    # ------------------------------------------------------------------ #
    def search(
        self, query: str | StructuredQuery, locale: str | None = None, top_k: int | None = None
    ) -> SearchResponse:
        """Search the locale's catalogue for a raw query or a Phase 2 ``StructuredQuery``."""
        started = time.perf_counter()
        structured = (
            query if isinstance(query, StructuredQuery) else self.processor.process(query, locale)
        )
        loc = locale or structured.locale
        if loc is None:
            raise ValueError("a locale is required (pass locale= or a StructuredQuery with one)")
        if structured.locale is not None and locale is not None and structured.locale != locale:
            raise ValueError(
                f"locale {locale!r} does not match the structured query's {structured.locale!r}"
            )
        cfg = self.config.retrieval
        k = cfg.default_top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k must be >= 1")
        parsed = time.perf_counter()
        index = self.index(loc)
        loaded = time.perf_counter()

        retrieval = self.retrieve(structured, index, depth=max(k, cfg.search.candidate_depth))
        hits = retrieval.hits
        scored = time.perf_counter()
        merged = merge_variants(hits, cfg.search.merge_policy, cfg.search.corrected_weight)[:k]
        rows = index.docs.take(np.array([h.doc_id for h in merged], dtype=np.int64)).to_pylist()
        results = [
            RetrievedProduct(
                rank=rank,
                product_id=row["product_id"],
                product_locale=loc,
                title=row["title"],
                brand=row["brand"],
                snippet=(row["title"] or "")[: cfg.search.snippet_chars],
                score=round(hit.score, 6),
                bm25_score=round(hit.bm25_score, 6),
                original_query_score=None if hit.original is None else round(hit.original, 6),
                corrected_query_score=None if hit.corrected is None else round(hit.corrected, 6),
                matched_query_variant=hit.variant,
                metadata={"doc_id": hit.doc_id},
            )
            for rank, (hit, row) in enumerate(zip(merged, rows, strict=True), start=1)
        ]
        done = time.perf_counter()
        return SearchResponse(
            original_query=structured.original_query,
            normalised_query=structured.normalised_query,
            retrieval_query=structured.retrieval_query,
            corrected_query_variant=structured.corrected_query_variant,
            locale=loc,
            top_k=k,
            total_candidates=retrieval.total_candidates,
            candidates_per_variant={v: h.matched_docs for v, h in hits.items()},
            unknown_terms={v: h.unknown_terms for v, h in hits.items() if h.unknown_terms},
            applied_filters=retrieval.applied_filters,
            unsupported_filters=retrieval.unsupported_filters,
            ignored_hints=retrieval.ignored_hints,
            merge_policy=cfg.search.merge_policy,
            results=results,
            timing_ms={
                "query_processing": round(1000 * (parsed - started), 3),
                "index_load": round(1000 * (loaded - parsed), 3),
                "bm25_scoring": round(1000 * (scored - loaded), 3),
                "merge_and_lookup": round(1000 * (done - scored), 3),
                "total": round(1000 * (done - started), 3),
            },
            index_version=INDEX_FORMAT_VERSION,
            index_fingerprint=index.fingerprint,
            structured_query=structured,
        )

    def retrieve(self, structured: StructuredQuery, index: BM25Index, depth: int) -> Retrieval:
        """Score every query variant and collect filter bookkeeping."""
        cfg = self.config.retrieval
        applied: dict[str, object] = {"locale": index.locale}
        unsupported: dict[str, str] = {}
        ignored: dict[str, str] = {}
        mask = None
        brand_keys = [b.brand_key for b in structured.brands if b.role == "product"]
        if cfg.search.apply_brand_filter and brand_keys:
            mask = index.brand_mask(brand_keys)
            applied["brand"] = brand_keys
        if structured.price_operator is not None:
            unsupported["price"] = "the ESCI product catalogue has no price field"
        if "category" in structured.hints:
            ignored["category"] = "soft hint only; the ESCI catalogue has no category field"

        variants = {ORIGINAL: structured.retrieval_query}
        use_corrected = (
            cfg.search.use_corrected_variant and cfg.search.merge_policy != "original_only"
        )
        if use_corrected and structured.corrected_query_variant:
            variants[CORRECTED] = structured.corrected_query_variant
        hits: dict[str, VariantHits] = {}
        matched = np.zeros(index.n_docs, dtype=bool)
        for name, text in variants.items():
            term_ids, unknown = index.term_ids(analyze(text, cfg.tokenization))
            scores = index.scorer.score(term_ids)
            if mask is not None:
                scores = np.where(mask, scores, 0.0)
            positive = scores > 0
            matched |= positive
            doc_ids, values = best_k(scores, depth)
            hits[name] = VariantHits(doc_ids, values, int(positive.sum()), unknown)
        return Retrieval(hits, int(matched.sum()), applied, unsupported, ignored)


def merge_variants(
    hits: dict[str, VariantHits], policy: str, corrected_weight: float
) -> list[MergedHit]:
    """Deterministically merge per-variant candidates (see module docstring)."""
    original = hits.get(ORIGINAL)
    corrected = hits.get(CORRECTED) if policy != "original_only" else None
    raw: dict[int, list[float | None]] = {}
    for slot, variant in ((0, original), (1, corrected)):
        if variant is None:
            continue
        for doc, value in zip(variant.doc_ids.tolist(), variant.scores.tolist(), strict=True):
            raw.setdefault(doc, [None, None])[slot] = value
    top_o = float(original.scores[0]) if original is not None and original.scores.size else 0.0
    top_c = float(corrected.scores[0]) if corrected is not None and corrected.scores.size else 0.0
    merged: list[MergedHit] = []
    for doc, (o, c) in raw.items():
        norm_o = o / top_o if o is not None and top_o > 0 else 0.0
        norm_c = corrected_weight * (c / top_c) if c is not None and top_c > 0 else 0.0
        if norm_o >= norm_c:
            score, bm25 = norm_o, o
        else:
            score, bm25 = norm_c, c
        variant = (
            BOTH if o is not None and c is not None else (ORIGINAL if o is not None else CORRECTED)
        )
        merged.append(MergedHit(doc, min(score, 1.0), float(bm25 or 0.0), o, c, variant))
    merged.sort(
        key=lambda h: (-h.score, -(h.original if h.original is not None else -1.0), h.doc_id)
    )
    return merged


@lru_cache(maxsize=1)
def get_search_engine() -> BM25SearchEngine:
    """Process-wide engine using the project configuration."""
    from src.utils.config import get_config

    return BM25SearchEngine(get_config())


def search_products(
    query: str | StructuredQuery,
    locale: str | None = None,
    top_k: int | None = None,
    *,
    engine: BM25SearchEngine | None = None,
) -> SearchResponse:
    """High-level BM25 search for a raw query or a Phase 2 ``StructuredQuery``."""
    return (engine or get_search_engine()).search(query, locale, top_k)
