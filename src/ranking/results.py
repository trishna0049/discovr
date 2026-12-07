"""Pydantic schema of personalised ranking responses (retrieval provenance kept)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.query.schema import StructuredQuery
from src.retrieval.hybrid_results import SourceRank


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RankedProduct(_Model):
    """One re-ranked product: final rank, model score and its Phase 4 provenance."""

    rank: int = Field(ge=1)
    product_id: str
    product_locale: str
    title: str | None = None
    brand: str | None = None
    ranking_score: float | None = None  # XGBRanker score; None when RRF order is used
    rrf_rank: int = Field(ge=1)
    rrf_score: float = Field(ge=0.0)
    sources: dict[str, SourceRank] = Field(default_factory=dict)


class PersonalizedSearchResponse(_Model):
    """A ranked response with the strategy that produced it.

    ``strategy`` is ``personalized`` (user features used), ``non_personalized`` (cold
    start / sparse history: query-product features only) or ``hybrid_rrf`` (no model:
    the Phase 4 order). ``fallback_reason`` explains any step down.
    """

    original_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    locale: str
    top_k: int
    user_id: str | None = None
    user_segment: str
    user_history_interactions: int = Field(ge=0)
    strategy: str
    fallback_reason: str | None = None
    model: dict[str, Any] = Field(default_factory=dict)
    candidates: int = Field(ge=0)
    results: list[RankedProduct] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    index_fingerprints: dict[str, str] = Field(default_factory=dict)
    structured_query: StructuredQuery
