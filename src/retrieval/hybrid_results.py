"""Structured semantic and hybrid retrieval results (Pydantic v2, frozen, no extras)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.query.schema import StructuredQuery


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SemanticProduct(_Model):
    """One product from semantic search.

    ``score`` is the best cosine similarity over the searched query variants;
    ``original_query_score`` / ``corrected_query_score`` are per-variant cosines
    (``None`` if the product was not in that variant's top candidates).
    """

    rank: int = Field(ge=1)
    product_id: str
    product_locale: str
    title: str | None = None
    brand: str | None = None
    score: float
    original_query_score: float | None = None
    corrected_query_score: float | None = None
    matched_query_variant: str  # original | corrected | both
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticSearchResponse(_Model):
    """A semantic (dense) search response."""

    original_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    locale: str
    top_k: int
    searched_variants: dict[str, str] = Field(default_factory=dict)  # variant -> text
    skipped_variants: dict[str, str] = Field(default_factory=dict)  # variant -> reason
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    unsupported_filters: dict[str, str] = Field(default_factory=dict)
    ignored_hints: dict[str, str] = Field(default_factory=dict)
    results: list[SemanticProduct] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    model: dict[str, Any] = Field(default_factory=dict)
    index_type: str
    index_fingerprint: str
    structured_query: StructuredQuery


class SourceRank(_Model):
    """Rank (1-based) and raw score of a product in one source list."""

    rank: int = Field(ge=1)
    score: float


class HybridProduct(_Model):
    """One product from hybrid (RRF) retrieval with per-source provenance."""

    rank: int = Field(ge=1)
    product_id: str
    product_locale: str
    title: str | None = None
    brand: str | None = None
    rrf_score: float = Field(ge=0.0)
    sources: dict[str, SourceRank] = Field(default_factory=dict)


class HybridSearchResponse(_Model):
    """A hybrid (BM25 + semantic, Reciprocal Rank Fusion) response."""

    original_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    locale: str
    top_k: int
    rrf_k: float
    source_weights: dict[str, float]
    candidate_depth: int
    candidates_per_source: dict[str, int] = Field(default_factory=dict)
    fused_candidates: int
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    unsupported_filters: dict[str, str] = Field(default_factory=dict)
    ignored_hints: dict[str, str] = Field(default_factory=dict)
    results: list[HybridProduct] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    index_fingerprints: dict[str, str] = Field(default_factory=dict)
    structured_query: StructuredQuery
