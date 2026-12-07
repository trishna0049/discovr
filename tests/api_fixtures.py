"""Shared Phase 6 test helpers: a fake ranker and a service built around it.

The fake stands in for the expensive components (BM25 / FAISS indexes, the E5 encoder
and the XGBoost models); the Phase 2 query processor is the real one over the small
fixture vocabulary, so ``process_query`` runs for real.
"""

from __future__ import annotations

from typing import Any

from src.api.dependencies import OK, SearchService, SimulatedUser
from src.api.schemas import ComponentHealth
from src.query import QueryProcessor
from src.query.schema import StructuredQuery
from src.ranking.results import PersonalizedSearchResponse, RankedProduct
from src.retrieval.hybrid_results import SourceRank
from src.utils.config import AppConfig
from tests.query_fixtures import fixture_vocabulary

USERS = {
    u.user_id: u
    for u in (
        SimulatedUser("sim-us-00001", "us", 40, "established"),
        SimulatedUser("sim-us-00002", "us", 2, "sparse"),
        SimulatedUser("sim-us-00003", "us", 0, "cold"),
        SimulatedUser("sim-es-00001", "es", 25, "established"),
    )
}


def ranked_products(n: int = 12, locale: str = "us") -> list[RankedProduct]:
    """``n`` products with descending XGBoost scores."""
    return [
        RankedProduct(
            rank=i,
            product_id=f"P{i:03d}",
            product_locale=locale,
            title=f"Product {i}",
            brand="Acme" if i % 2 else None,
            ranking_score=round(1.0 - i / 100, 4),
            rrf_rank=i,
            rrf_score=round(1 / (60 + i), 6),
            sources={"bm25_original": SourceRank(rank=i, score=10.0 - i)},
        )
        for i in range(1, n + 1)
    ]


class FakeRanker:
    """Records calls; ranks like the Phase 5 ranker would choose its strategy."""

    min_history = 3
    personalized_model = object()
    base_model = object()

    def __init__(
        self,
        results: list[RankedProduct] | None = None,
        *,
        error: Exception | None = None,
        history: dict[str, int] | None = None,
    ) -> None:
        self.results = ranked_products() if results is None else results
        self.error = error
        self.history = {u.user_id: u.history_interactions for u in USERS.values()}
        self.history.update(history or {})
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: StructuredQuery,
        locale: str,
        user_id: str | None = None,
        top_k: int | None = None,
    ) -> PersonalizedSearchResponse:
        self.calls.append({"query": query, "locale": locale, "user_id": user_id, "top_k": top_k})
        if self.error is not None:
            raise self.error
        n = self.history.get(user_id or "", 0)
        if n >= self.min_history:
            strategy, segment, reason = "personalized", "established", None
        elif user_id is None:
            strategy, segment, reason = "non_personalized", "cold", "anonymous user (no history)"
        else:
            strategy, segment = "non_personalized", "sparse" if n else "cold"
            reason = f"sparse history ({n} < 3 interactions)" if n else "cold-start user"
        k = top_k or 10
        return PersonalizedSearchResponse(
            original_query=query.original_query,
            retrieval_query=query.retrieval_query,
            corrected_query_variant=query.corrected_query_variant,
            locale=locale,
            top_k=k,
            user_id=user_id,
            user_segment=segment,
            user_history_interactions=n,
            strategy=strategy,
            fallback_reason=reason,
            candidates=10 * len(self.results),
            results=[r.model_copy(update={"product_locale": locale}) for r in self.results[:k]],
            timing_ms={"retrieval": 2.0, "ranking": 1.0, "lookup": 0.5, "total": 3.5},
            structured_query=query,
        )


def fake_processor(config: AppConfig) -> QueryProcessor:
    """The real Phase 2 processor over the fixture vocabulary."""
    return QueryProcessor(config.query, fixture_vocabulary())


def make_service(
    config: AppConfig,
    ranker: Any = None,
    *,
    processor: QueryProcessor | str | None = "default",
    locales: dict[str, ComponentHealth] | None = None,
    components: dict[str, ComponentHealth] | None = None,
) -> SearchService:
    """A service whose components are all ``ok`` unless overridden."""
    base = {
        name: ComponentHealth(status=OK)
        for name in (
            "query_processor",
            "embedding_model",
            "ranker_base",
            "ranker_personalized",
            "simulated_users",
            "product_categories",
        )
    }
    base.update(components or {})
    states = {loc: ComponentHealth(status=OK) for loc in config.retrieval.locales}
    states.update(locales or {})
    return SearchService(
        config,
        processor=fake_processor(config) if processor == "default" else processor,
        ranker=ranker or FakeRanker(),
        users=USERS,
        components=base,
        locales=states,
        startup_seconds=0.1,
    )
