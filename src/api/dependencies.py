"""Shared application components, loaded once at startup and reused by every request.

:class:`SearchService` wires the existing pipeline together; it adds no retrieval or
ranking logic of its own::

    request -> process_query()                     (Phase 2, unchanged)
            -> PersonalizedRanker.search()         (Phase 4 hybrid retrieval + Phase 5
                                                    XGBoost re-ranking, cold-start and
                                                    hybrid-RRF fallbacks, unchanged)
            -> SearchResponse

What the service adds is application policy around user ids (Phase 5 never had to
handle them): an id that is not a simulated user, or a simulated user of another
locale, is searched *anonymously* and the response says why.

Loading never builds anything: the query vocabulary, BM25 / FAISS indexes and XGBoost
models must already exist. Every component's state is recorded from what actually
happened while loading it and from a warm-up search per locale, and ``GET /health``
reports exactly that.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from fastapi import HTTPException, Request

from src.api.schemas import (
    ComponentHealth,
    HealthResponse,
    PriceFilterOut,
    ProductResult,
    QueryCorrectionOut,
    QueryInfo,
    SearchResponse,
    SimulatedUserOut,
    UserInfo,
)
from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import history_segment, load_interactions
from src.query.processor import QueryProcessor, process_query
from src.query.schema import StructuredQuery
from src.ranking.candidates import metadata_categories_enabled
from src.ranking.model import RankerModel, RankerModelError
from src.ranking.ranker import HYBRID_RRF, PERSONALIZED, PersonalizedRanker
from src.ranking.results import PersonalizedSearchResponse
from src.utils.config import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

OK, DEGRADED, UNAVAILABLE, NOT_LOADED = "ok", "degraded", "unavailable", "not_loaded"
# Neutral warm-up queries: they exercise the whole pipeline once per locale at startup.
WARMUP_QUERIES: dict[str, str] = {"us": "usb cable", "es": "cable usb", "jp": "USB ケーブル"}
MAX_DETAIL_CHARS = 300


class ServiceUnavailableError(RuntimeError):
    """The request cannot be served (component missing); maps to HTTP 503."""


class InvalidSearchError(ValueError):
    """The request breaks a configured limit; maps to HTTP 422."""


@dataclass(frozen=True)
class SimulatedUser:
    """A simulated user as the application sees it (observable history only)."""

    user_id: str
    locale: str
    history_interactions: int
    segment: str


def _detail(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= MAX_DETAIL_CHARS else text[: MAX_DETAIL_CHARS - 3] + "..."


def serving_config(config: AppConfig) -> AppConfig:
    """``config`` adapted for serving, in memory only (the YAML file is not changed).

    * the index caches keep every preloaded locale resident (no reload between requests);
    * the query vocabulary is never built at startup (a missing one is reported).
    """
    keep = len(config.api.preload_locales)
    retrieval = config.retrieval
    index = replace(
        retrieval.index, max_cached_indexes=max(retrieval.index.max_cached_indexes, keep)
    )
    semantic = replace(
        config.semantic, max_cached_indexes=max(config.semantic.max_cached_indexes, keep)
    )
    query = replace(config.query, build_vocabulary_if_missing=False)
    return replace(
        config, retrieval=replace(retrieval, index=index), semantic=semantic, query=query
    )


class SearchService:
    """The loaded pipeline plus component states; thread-safe through one lock."""

    def __init__(
        self,
        config: AppConfig,
        *,
        processor: QueryProcessor | None,
        ranker: PersonalizedRanker | Any,
        users: Mapping[str, SimulatedUser] | None = None,
        components: Mapping[str, ComponentHealth] | None = None,
        locales: Mapping[str, ComponentHealth] | None = None,
        startup_seconds: float | None = None,
    ) -> None:
        self.config = config
        self.processor = processor
        self.ranker = ranker
        self.users: dict[str, SimulatedUser] = dict(users or {})
        self.components: dict[str, ComponentHealth] = dict(components or {})
        self.locales: dict[str, ComponentHealth] = {
            loc: ComponentHealth(status=NOT_LOADED, detail="loaded on first request")
            for loc in config.retrieval.locales
        }
        self.locales.update(locales or {})
        self.startup_seconds = startup_seconds
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, config: AppConfig, *, hybrid: Any = None) -> SearchService:
        """Load every component once; failures are recorded, never raised.

        ``hybrid`` (an existing :class:`HybridSearchEngine`) is for tests; by default it
        is created from the configuration with a processor loaded from the cache.
        """
        started = time.perf_counter()
        cfg = serving_config(config)
        components: dict[str, ComponentHealth] = {}

        processor: QueryProcessor | None = None
        if hybrid is None:
            from src.query.vocabulary import load_or_build_vocabulary
            from src.retrieval.hybrid import HybridSearchEngine

            try:
                processor = QueryProcessor(cfg.query, load_or_build_vocabulary(cfg))
                components["query_processor"] = ComponentHealth(status=OK)
            except Exception as exc:  # missing / stale vocabulary: reported, not rebuilt
                logger.exception("Query processor unavailable")
                components["query_processor"] = ComponentHealth(
                    status=UNAVAILABLE, detail=_detail(exc)
                )
            hybrid = HybridSearchEngine(cfg, processor=processor)
        else:
            processor = hybrid.processor
            components["query_processor"] = ComponentHealth(status=OK)

        try:
            hybrid.semantic.embedder  # noqa: B018 - loads the E5 query encoder now
            components["embedding_model"] = ComponentHealth(
                status=OK, detail=cfg.embedding.model_name
            )
        except Exception as exc:
            logger.exception("Embedding model unavailable")
            components["embedding_model"] = ComponentHealth(status=UNAVAILABLE, detail=_detail(exc))

        models: dict[str, RankerModel | None] = {}
        for name in ("base", "personalized"):
            try:
                models[name] = RankerModel.load(cfg.ranking.dir / name)
                components[f"ranker_{name}"] = ComponentHealth(
                    status=OK, detail=f"trained_at {models[name].metadata.get('trained_at')}"
                )
            except (RankerModelError, OSError, ValueError) as exc:
                logger.warning("Ranker %s unavailable: %s", name, exc)
                models[name] = None
                components[f"ranker_{name}"] = ComponentHealth(
                    status=UNAVAILABLE, detail=_detail(exc)
                )

        users: dict[str, SimulatedUser] = {}
        try:
            users_frame, interactions = load_interactions(cfg.personalization.interactions_dir)
            profiles = InteractionProfiles(interactions)
            for row in users_frame[["user_id", "locale"]].itertuples(index=False):
                n = profiles.n_interactions(str(row.user_id))
                users[str(row.user_id)] = SimulatedUser(
                    str(row.user_id),
                    str(row.locale),
                    n,
                    history_segment(n, cfg.personalization),
                )
            components["simulated_users"] = ComponentHealth(
                status=OK, detail=f"{len(users)} simulated users"
            )
        except Exception as exc:
            logger.warning("No simulated interactions; every user is anonymous: %s", exc)
            profiles = InteractionProfiles.empty()
            components["simulated_users"] = ComponentHealth(status=UNAVAILABLE, detail=_detail(exc))

        ranker = PersonalizedRanker(
            cfg,
            hybrid=hybrid,
            base_model=models["base"],
            personalized_model=models["personalized"],
            profiles=profiles,
        )
        for name, issue in ranker.model_issues.items():  # e.g. category-setting mismatch
            components[f"ranker_{name}"] = ComponentHealth(status=UNAVAILABLE, detail=issue)

        service = cls(cfg, processor=processor, ranker=ranker, users=users, components=components)
        if processor is not None and components["embedding_model"].status == OK:
            for locale in cfg.api.preload_locales:
                service._load_locale(locale)
            service._check_categories()
            service._warm_up_personalized()
        else:
            for locale in cfg.retrieval.locales:
                service.locales[locale] = ComponentHealth(
                    status=UNAVAILABLE, detail="query processor or embedding model unavailable"
                )
        service.startup_seconds = round(time.perf_counter() - started, 2)
        logger.info(
            "Search service loaded in %.1f s: %s",
            service.startup_seconds,
            {k: v.status for k, v in {**service.components, **service.locales}.items()},
        )
        return service

    def _load_locale(self, locale: str) -> None:
        """Load both indexes of ``locale`` and run one warm-up search through the pipeline."""
        try:
            bm25 = self.ranker.hybrid.bm25.index(locale)
            semantic = self.ranker.hybrid.semantic.index(locale)
            self.ranker.categories(locale)  # category lookup (us only; cached file)
            warm = self._run(WARMUP_QUERIES.get(locale, "usb"), locale, None)
        except Exception as exc:
            logger.exception("Locale %s unavailable", locale)
            self.locales[locale] = ComponentHealth(status=UNAVAILABLE, detail=_detail(exc))
            return
        detail = f"{bm25.n_docs} products (BM25), {semantic.ids.num_rows} vectors (FAISS)"
        if warm[1].strategy == HYBRID_RRF and self.ranker.base_model is not None:
            # the base model is loaded but failed on real features: searches still work
            self.locales[locale] = ComponentHealth(
                status=DEGRADED, detail=f"{detail}; warm-up fell back: {warm[1].fallback_reason}"
            )
            return
        self.locales[locale] = ComponentHealth(status=OK, detail=detail)

    def _check_categories(self) -> None:
        """Report whether the Amazon-metadata category lookup the models expect is present."""
        if not metadata_categories_enabled(self.config):
            self.components["product_categories"] = ComponentHealth(
                status=OK, detail="category features disabled"
            )
            return
        cfg = self.config
        missing = [
            loc
            for loc in cfg.experiments.metadata_enrichment.allowed_locales
            if loc in cfg.retrieval.locales
            and not (cfg.ranking.dir / "categories" / f"{loc}.parquet").is_file()
        ]
        if missing:
            self.components["product_categories"] = ComponentHealth(
                status=DEGRADED,
                detail=f"category lookup missing for {missing}: category features are missing",
            )
        else:
            self.components["product_categories"] = ComponentHealth(status=OK)

    def _warm_up_personalized(self) -> None:
        """Score once with the personalised model for an eligible user (if any is loaded)."""
        if self.ranker.personalized_model is None:
            return
        for user in sorted(self.users.values(), key=lambda u: u.user_id):
            ready = self.locales.get(user.locale, ComponentHealth(status=NOT_LOADED))
            searchable = ready.status in (OK, DEGRADED)
            if searchable and user.history_interactions >= self.ranker.min_history:
                try:
                    resp = self._run(WARMUP_QUERIES.get(user.locale, "usb"), user.locale, user)[1]
                except Exception as exc:
                    logger.exception("Personalised warm-up failed")
                    resp, reason = None, _detail(exc)
                else:
                    reason = resp.fallback_reason
                if resp is None or resp.strategy != PERSONALIZED:
                    self.components["ranker_personalized"] = ComponentHealth(
                        status=DEGRADED, detail=f"warm-up search fell back: {reason}"
                    )
                return

    # ------------------------------------------------------------------ #
    # Requests
    # ------------------------------------------------------------------ #
    def health(self) -> HealthResponse:
        """Overall and per-component state."""
        from src import __version__

        searchable = [loc for loc, h in self.locales.items() if h.status in (OK, DEGRADED)]
        core = ("query_processor", "embedding_model")
        if (
            any(
                self.components.get(c, ComponentHealth(status=UNAVAILABLE)).status != OK
                for c in core
            )
            or not searchable
        ):
            status = "unavailable"
        elif any(h.status in (DEGRADED, UNAVAILABLE) for h in self.components.values()) or any(
            h.status in (DEGRADED, UNAVAILABLE) for h in self.locales.values()
        ):
            status = "degraded"
        else:
            status = "ok"
        return HealthResponse(
            status=status,
            searchable_locales=searchable,
            components=dict(self.components),
            locales=dict(self.locales),
            startup_seconds=self.startup_seconds,
            version=__version__,
        )

    def list_users(self, locale: str | None = None) -> list[SimulatedUserOut]:
        """Selectable simulated users (``locale`` filters)."""
        return [
            SimulatedUserOut(
                user_id=u.user_id,
                locale=u.locale,
                segment=u.segment,
                history_interactions=u.history_interactions,
                personalisation_eligible=u.history_interactions >= self.ranker.min_history,
            )
            for u in sorted(self.users.values(), key=lambda u: (u.locale, u.user_id))
            if locale is None or u.locale == locale
        ]

    def search(self, query: str, locale: str, user_id: str | None = None) -> SearchResponse:
        """Run the pipeline for one request.

        Raises:
            InvalidSearchError: the query is longer than ``api.max_query_chars``.
            ServiceUnavailableError: a required component or the locale is unavailable.
        """
        if self.processor is None:
            raise ServiceUnavailableError("query processing is unavailable; see GET /health")
        limit = self.config.api.max_query_chars
        if len(query) > limit:
            raise InvalidSearchError(f"query is longer than {limit} characters")
        started = time.perf_counter()
        with self._lock:
            state = self.locales.get(locale)
            if state is None:
                raise ServiceUnavailableError(f"locale {locale!r} is not configured")
            if state.status == NOT_LOADED:
                self._load_locale(locale)
                state = self.locales[locale]
            if state.status == UNAVAILABLE:
                raise ServiceUnavailableError(
                    f"search is unavailable for locale {locale!r}; see GET /health"
                )
            user, note = self._resolve_user(user_id, locale)
            structured, resp, query_ms = self._run(query, locale, user)
        total_ms = 1000 * (time.perf_counter() - started)
        return self._response(structured, resp, user_id, user, note, query_ms, total_ms)

    # ------------------------------------------------------------------ #
    def _resolve_user(
        self, user_id: str | None, locale: str
    ) -> tuple[SimulatedUser | None, str | None]:
        """The simulated user to rank for, or ``None`` (anonymous) with the reason."""
        if user_id is None:
            return None, None
        user = self.users.get(user_id)
        if user is None:
            return None, (
                f"user_id {user_id!r} is not a known simulated user, so the search ran anonymously"
            )
        if user.locale != locale:
            return None, (
                f"{user_id} is a simulated {user.locale} user; personalisation is only used "
                f"in the user's own locale, so the search ran anonymously"
            )
        return user, None

    def _run(
        self, query: str, locale: str, user: SimulatedUser | None
    ) -> tuple[StructuredQuery, PersonalizedSearchResponse, float]:
        """Phase 2 processing, then the Phase 5 ranker (which calls Phase 4 retrieval)."""
        t0 = time.perf_counter()
        structured = process_query(query, locale, processor=self.processor)
        query_ms = 1000 * (time.perf_counter() - t0)
        resp = self.ranker.search(
            structured,
            locale,
            user_id=None if user is None else user.user_id,
            top_k=self.config.api.results_per_query,
        )
        return structured, resp, query_ms

    def _response(
        self,
        structured: StructuredQuery,
        resp: PersonalizedSearchResponse,
        requested: str | None,
        user: SimulatedUser | None,
        note: str | None,
        query_ms: float,
        total_ms: float,
    ) -> SearchResponse:
        price = None
        if structured.min_price is not None or structured.max_price is not None:
            price = PriceFilterOut(
                min_price=structured.min_price,
                max_price=structured.max_price,
                currency=structured.currency,
            )
        reason = "; ".join(r for r in (note, resp.fallback_reason) if r) or None
        timing = {"query_processing": round(query_ms, 3)}
        timing.update({k: v for k, v in resp.timing_ms.items() if k != "total"})
        timing["total"] = round(total_ms, 3)
        return SearchResponse(
            query=QueryInfo(
                original_query=structured.original_query,
                normalised_query=structured.normalised_query,
                retrieval_query=structured.retrieval_query,
                corrected_query_variant=structured.corrected_query_variant,
                corrections=[
                    QueryCorrectionOut(original=c.original, corrected=c.corrected)
                    for c in structured.corrected_terms
                ],
                language=structured.language,
                brand=structured.brand,
                category=structured.category,
                price_filter=price,
            ),
            locale=resp.locale,
            user=UserInfo(
                requested_user_id=requested,
                recognised=user is not None,
                user_locale=None if user is None else user.locale,
                segment="anonymous" if user is None else resp.user_segment,
                history_interactions=0 if user is None else resp.user_history_interactions,
            ),
            candidates_retrieved=resp.candidates,
            ranking_method=resp.strategy,
            personalization_applied=resp.strategy == PERSONALIZED,
            fallback_reason=reason,
            results=[
                ProductResult(
                    rank=r.rank,
                    product_id=r.product_id,
                    title=r.title,
                    brand=r.brand,
                    score=r.rrf_score if r.ranking_score is None else r.ranking_score,
                    score_type="rrf" if r.ranking_score is None else "xgboost",
                    rrf_rank=r.rrf_rank,
                    rrf_score=r.rrf_score,
                    retrieval_sources=dict(r.sources),
                )
                for r in resp.results
            ],
            timing_ms=timing,
            processing_time_ms=round(total_ms, 3),
        )


def get_service(request: Request) -> SearchService:
    """FastAPI dependency: the service loaded at startup."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="The search service is still starting.")
    return service
