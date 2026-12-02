"""Structured retrieval results (Pydantic v2, same conventions as ``src.query.schema``)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.query.schema import StructuredQuery

QueryVariant = Literal["original", "corrected", "both"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RetrievedProduct(_Model):
    """One retrieved product.

    * ``score`` — the merge score used for ranking, in [0, 1]: each variant's BM25
      scores are divided by that variant's best score, and the product gets
      ``max(original, corrected_weight * corrected)``.
    * ``bm25_score`` — the raw BM25 score of the variant that gave ``score``.
    * ``original_query_score`` / ``corrected_query_score`` — raw BM25 scores for each
      query variant (``None`` if the product was not in that variant's candidates).
    """

    rank: int = Field(ge=1)
    product_id: str
    product_locale: str
    title: str | None = None
    brand: str | None = None
    snippet: str
    score: float = Field(ge=0.0, le=1.0)
    bm25_score: float = Field(ge=0.0)
    original_query_score: float | None = None
    corrected_query_score: float | None = None
    matched_query_variant: QueryVariant
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(_Model):
    """A full BM25 search response."""

    original_query: str
    normalised_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    locale: str
    top_k: int
    total_candidates: int  # documents matching at least one query term (any variant)
    candidates_per_variant: dict[str, int] = Field(default_factory=dict)
    unknown_terms: dict[str, list[str]] = Field(default_factory=dict)  # not in the index
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    unsupported_filters: dict[str, str] = Field(default_factory=dict)
    ignored_hints: dict[str, str] = Field(default_factory=dict)
    merge_policy: str
    results: list[RetrievedProduct] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    index_version: int
    index_fingerprint: str
    structured_query: StructuredQuery
