"""Request and response schemas of the DISCOVR search API (Pydantic v2).

Only fields that exist in the processed ESCI catalogue and the Phase 2-5 outputs are
returned. The catalogue has no prices, so no price field exists; a price expression in a
query is reported as *parsed but not applied*.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.retrieval.hybrid_results import SourceRank

Locale = Literal["us", "es", "jp"]
RankingMethod = Literal["personalized", "non_personalized", "hybrid_rrf"]
ComponentState = Literal["ok", "degraded", "unavailable", "not_loaded"]

LOCALE_NAMES: dict[str, str] = {"us": "English (US)", "es": "Spanish (ES)", "jp": "Japanese (JP)"}
SYNTHETIC_NOTICE = (
    "User IDs, interaction histories and personalisation refer to SIMULATED users "
    "(Phase 5); they are not real customer behaviour."
)
USER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"
MAX_USER_ID_CHARS = 64


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
class SearchRequest(BaseModel):
    """A search request. ``user_id`` is an optional *simulated* user identifier."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"query": "wireless earbuds", "locale": "us", "user_id": None}]
        },
    )

    query: str = Field(min_length=1, description="Raw search query.")
    locale: Locale = Field(description="Marketplace locale: us, es or jp.")
    user_id: str | None = Field(
        default=None,
        max_length=MAX_USER_ID_CHARS,
        pattern=USER_ID_PATTERN,
        description="Optional simulated user id (e.g. sim-us-00042); omit for anonymous.",
    )

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("locale", mode="before")
    @classmethod
    def _lower_locale(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("user_id", mode="before")
    @classmethod
    def _blank_user_is_anonymous(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value


# --------------------------------------------------------------------------- #
# Search response
# --------------------------------------------------------------------------- #
class QueryCorrectionOut(_Response):
    """One typo correction proposed by the Phase 2 processor (original kept)."""

    original: str
    corrected: str


class PriceFilterOut(_Response):
    """A price expression parsed from the query. Never applied: no catalogue prices."""

    min_price: float | None = None
    max_price: float | None = None
    currency: str | None = None
    applied: bool = False
    note: str = "The product catalogue has no prices, so this filter is not applied."


class QueryInfo(_Response):
    """How the Phase 2 query processor interpreted the query."""

    original_query: str
    normalised_query: str
    retrieval_query: str
    corrected_query_variant: str | None = None
    corrections: list[QueryCorrectionOut] = Field(default_factory=list)
    language: str
    brand: str | None = None
    category: str | None = None
    price_filter: PriceFilterOut | None = None


class UserInfo(_Response):
    """The user the search was ranked for (simulated users only)."""

    requested_user_id: str | None = None
    recognised: bool
    user_locale: str | None = None
    segment: str  # anonymous | cold | sparse | established
    history_interactions: int = Field(ge=0)


class ProductResult(_Response):
    """One ranked product. ``score`` is the final ranking score of ``score_type``."""

    rank: int = Field(ge=1)
    product_id: str
    title: str | None = None
    brand: str | None = None
    score: float
    score_type: Literal["xgboost", "rrf"]
    rrf_rank: int = Field(ge=1, description="Position in the Phase 4 hybrid (RRF) order.")
    rrf_score: float = Field(ge=0.0)
    retrieval_sources: dict[str, SourceRank] = Field(
        default_factory=dict, description="Rank and raw score per BM25 / semantic list."
    )


class SearchResponse(_Response):
    """Ranked results plus everything needed to explain how they were produced."""

    query: QueryInfo
    locale: Locale
    user: UserInfo
    candidates_retrieved: int = Field(ge=0)
    ranking_method: RankingMethod
    personalization_applied: bool
    fallback_reason: str | None = None
    results: list[ProductResult] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    processing_time_ms: float = Field(ge=0.0)
    notice: str = SYNTHETIC_NOTICE


# --------------------------------------------------------------------------- #
# Users and health
# --------------------------------------------------------------------------- #
class SimulatedUserOut(_Response):
    """A selectable simulated user (observable history size only; no latent preferences)."""

    user_id: str
    locale: str
    segment: str
    history_interactions: int = Field(ge=0)
    personalisation_eligible: bool


class UsersResponse(_Response):
    """Simulated users, optionally filtered by locale."""

    users: list[SimulatedUserOut]
    min_history_interactions: int
    notice: str = SYNTHETIC_NOTICE


class ComponentHealth(_Response):
    """State of one component as verified at load time (and on lazy loads)."""

    status: ComponentState
    detail: str | None = None


class HealthResponse(_Response):
    """Overall state: ``ok``, ``degraded`` (searchable, with fallbacks) or ``unavailable``."""

    status: Literal["ok", "degraded", "unavailable"]
    searchable_locales: list[str]
    components: dict[str, ComponentHealth]
    locales: dict[str, ComponentHealth]
    startup_seconds: float | None = None
    version: str


class ErrorResponse(_Response):
    """Error body (no internal details)."""

    detail: str
    errors: list[dict[str, str]] | None = None
