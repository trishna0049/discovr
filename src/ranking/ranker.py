"""Personalised re-ranking of Phase 4 hybrid candidates.

Request flow (:meth:`PersonalizedRanker.search`)::

    query, locale, user_id
      -> Phase 2 StructuredQuery
      -> Phase 4 candidate lists (BM25 + semantic, original + corrected) -> RRF top N
      -> query / product records and features
      -> strategy:  personalized      user has >= min_history_interactions
                    non_personalized  cold or sparse user (or no personalised model)
                    hybrid_rrf        no model available, or scoring failed
      -> candidates sorted by model score (ties: RRF rank), provenance kept

Cold start: a user without history gets the non-personalised model (query-product
features only); no preference is invented. A product without interactions keeps its
retrieval and content features; its popularity is missing (NaN), not zero.

A model trained with a different metadata-category setting (Phase 1 decision A3) than
the current one is not used: it is dropped with a warning, the next fallback applies
and ``fallback_reason`` says why.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import history_segment, load_interactions
from src.query.schema import StructuredQuery
from src.ranking.candidates import (
    candidate_rows,
    fuse_lists,
    load_product_categories,
    metadata_categories_enabled,
    product_records,
    query_record,
)
from src.ranking.features import RankingFeatureBuilder
from src.ranking.model import RankerModel, RankerModelError, check_metadata_categories
from src.ranking.results import PersonalizedSearchResponse, RankedProduct
from src.retrieval.fusion import FusedCandidate
from src.retrieval.hybrid_results import SourceRank
from src.retrieval.semantic import resolve_query
from src.utils.config import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

PERSONALIZED = "personalized"
NON_PERSONALIZED = "non_personalized"
HYBRID_RRF = "hybrid_rrf"


@dataclass(frozen=True)
class Strategy:
    """Chosen ranking strategy for a user."""

    name: str
    segment: str
    history: int
    reason: str | None = None


def rank_candidates(
    model: RankerModel | None,
    features: pd.DataFrame,
    rrf_ranks: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Order of candidates (indices) and their scores.

    Sorted by descending model score, ties broken by RRF rank. Without a model the RRF
    order is returned with ``None`` scores.
    """
    rrf = np.asarray(rrf_ranks, dtype=float)
    if model is None:
        return np.argsort(rrf, kind="stable"), None
    scores = model.predict(features)
    return np.lexsort((rrf, -scores.astype(np.float64))), scores


class PersonalizedRanker:
    """XGBRanker re-ranking on top of :class:`HybridSearchEngine` with cold-start fallback."""

    def __init__(
        self,
        config: AppConfig,
        *,
        hybrid: Any = None,
        base_model: RankerModel | None = None,
        personalized_model: RankerModel | None = None,
        profiles: InteractionProfiles | None = None,
    ) -> None:
        self.config = config
        if hybrid is None:
            from src.retrieval.hybrid import HybridSearchEngine

            hybrid = HybridSearchEngine(config)
        self.hybrid = hybrid
        self.model_issues: dict[str, str] = {}
        self.base_model = self._compatible("base", base_model)
        self.personalized_model = self._compatible("personalized", personalized_model)
        self.profiles = profiles or InteractionProfiles.empty()
        self.min_history = config.personalization.min_history_interactions
        self._categories: dict[str, dict[str, tuple[str, ...]]] = {}
        self._builders = {
            "base": RankingFeatureBuilder("base"),
            "personalized": RankingFeatureBuilder("personalized", self.profiles),
        }

    @classmethod
    def load(cls, config: AppConfig, *, hybrid: Any = None) -> PersonalizedRanker:
        """Load saved models and the simulated interaction profiles if present."""
        models: dict[str, RankerModel | None] = {}
        for name in ("base", "personalized"):
            try:
                models[name] = RankerModel.load(config.ranking.dir / name)
            except RankerModelError as exc:
                logger.warning("Ranker %s unavailable: %s", name, exc)
                models[name] = None
        try:
            _, interactions = load_interactions(config.personalization.interactions_dir)
            profiles = InteractionProfiles(interactions)
        except FileNotFoundError as exc:
            logger.warning("No simulated interactions; every user is cold: %s", exc)
            profiles = InteractionProfiles.empty()
        return cls(
            config,
            hybrid=hybrid,
            base_model=models["base"],
            personalized_model=models["personalized"],
            profiles=profiles,
        )

    def _compatible(self, name: str, model: RankerModel | None) -> RankerModel | None:
        """``model``, or ``None`` if its category-feature setting differs from the config."""
        if model is None:
            return None
        try:
            check_metadata_categories(model, metadata_categories_enabled(self.config))
        except RankerModelError as exc:
            logger.warning("Ranker %s not used: %s", name, exc)
            self.model_issues[name] = "metadata-category setting differs from training"
            return None
        return model

    # ------------------------------------------------------------------ #
    def strategy_for(self, user_id: str | None) -> Strategy:
        """Pick the ranking strategy from the user's history and the loaded models."""
        history = self.profiles.n_interactions(user_id)
        segment = history_segment(history, self.config.personalization)
        if history >= self.min_history and self.personalized_model is not None:
            return Strategy(PERSONALIZED, segment, history)
        if history >= self.min_history:
            reason = "personalised model unavailable"
            if issue := self.model_issues.get("personalized"):
                reason += f" ({issue})"
        elif user_id is None:
            reason = "anonymous user (no history)"
        elif history == 0:
            reason = "cold-start user (no history)"
        else:
            reason = f"sparse history ({history} < {self.min_history} interactions)"
        if self.base_model is not None:
            return Strategy(NON_PERSONALIZED, segment, history, reason)
        unavailable = "no ranking model available"
        if issue := self.model_issues.get("base"):
            unavailable += f" ({issue})"
        return Strategy(HYBRID_RRF, segment, history, f"{reason}; {unavailable}")

    def features(
        self,
        strategy: str,
        locale: str,
        candidates: pd.DataFrame,
        queries: pd.DataFrame,
        products: pd.DataFrame,
        sessions: dict[int, str | None],
    ) -> pd.DataFrame:
        """Feature frame for ``strategy`` (base features for the non-personalised model)."""
        name = "personalized" if strategy == PERSONALIZED else "base"
        return self._builders[name].build(locale, candidates, queries, products, sessions)

    def search(
        self,
        query: str | StructuredQuery,
        locale: str | None = None,
        user_id: str | None = None,
        top_k: int | None = None,
    ) -> PersonalizedSearchResponse:
        """Retrieve with the Phase 4 hybrid system and re-rank for ``user_id``."""
        started = time.perf_counter()
        structured, loc = resolve_query(self.hybrid.processor, query, locale)
        k = self.config.retrieval.default_top_k if top_k is None else top_k
        if k < 1:
            raise ValueError("top_k must be >= 1")
        lists = self.hybrid.candidate_lists(structured, loc).lists
        fused = fuse_lists(self.config, lists)
        retrieved = time.perf_counter()
        strategy = self.strategy_for(user_id)
        tok = self.config.retrieval.tokenization
        cand = pd.DataFrame(candidate_rows(0, fused))
        queries = pd.DataFrame([query_record(0, structured, lists, tok)])
        index = self.hybrid.bm25.index(loc)
        products = product_records(
            index.docs, index.scorer.doc_len, cand["product_id"], tok, self.categories(loc)
        )
        name, reason = strategy.name, strategy.reason
        model = {PERSONALIZED: self.personalized_model, NON_PERSONALIZED: self.base_model}.get(name)
        order, scores = np.arange(len(cand)), None
        if fused:
            try:
                feats = self.features(name, loc, cand, queries, products, {0: user_id})
                order, scores = rank_candidates(model, feats, cand["rrf_rank"].to_numpy())
            except Exception as exc:  # never fail a search because of the ranking layer
                logger.exception("Re-ranking failed; falling back to hybrid RRF order")
                name, reason = HYBRID_RRF, f"ranking error: {type(exc).__name__}"
                order, scores = rank_candidates(None, pd.DataFrame(), cand["rrf_rank"])
        ranked = time.perf_counter()
        results = self._products(fused, loc, order[:k], scores, products)
        done = time.perf_counter()
        return PersonalizedSearchResponse(
            original_query=structured.original_query,
            retrieval_query=structured.retrieval_query,
            corrected_query_variant=structured.corrected_query_variant,
            locale=loc,
            top_k=k,
            user_id=user_id,
            user_segment=strategy.segment,
            user_history_interactions=strategy.history,
            strategy=name,
            fallback_reason=reason,
            model=self._model_info(model if name != HYBRID_RRF else None),
            candidates=len(fused),
            results=results,
            timing_ms={
                "retrieval": round(1000 * (retrieved - started), 3),
                "ranking": round(1000 * (ranked - retrieved), 3),
                "lookup": round(1000 * (done - ranked), 3),
                "total": round(1000 * (done - started), 3),
            },
            index_fingerprints={
                "bm25": self.hybrid.bm25.index(loc).fingerprint,
                "semantic": self.hybrid.semantic.index(loc).fingerprint,
            },
            structured_query=structured,
        )

    def categories(self, locale: str) -> dict[str, tuple[str, ...]]:
        """Product category lookup of ``locale`` (empty outside the allowed locales)."""
        if locale not in self._categories:
            try:
                self._categories[locale] = load_product_categories(self.config, locale)
            except (OSError, ValueError) as exc:
                logger.warning("No product categories for %s: %s", locale, exc)
                self._categories[locale] = {}
        return self._categories[locale]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _model_info(model: RankerModel | None) -> dict[str, Any]:
        if model is None:
            return {}
        return {
            "feature_set": model.feature_set,
            "model_sha256": model.metadata.get("model_sha256"),
            "trained_at": model.metadata.get("trained_at"),
        }

    def _products(
        self,
        fused: list[FusedCandidate],
        locale: str,
        order: np.ndarray,
        scores: np.ndarray | None,
        products: pd.DataFrame,
    ) -> list[RankedProduct]:
        titles = self.hybrid._products([fused[i] for i in order], locale)
        out = []
        for rank, (i, info) in enumerate(zip(order, titles, strict=True), 1):
            cand = fused[int(i)]
            out.append(
                RankedProduct(
                    rank=rank,
                    product_id=cand.product_id,
                    product_locale=cand.locale,
                    title=info.title,
                    brand=info.brand,
                    ranking_score=None if scores is None else round(float(scores[i]), 6),
                    rrf_rank=int(i) + 1,
                    rrf_score=round(cand.rrf_score, 8),
                    sources={
                        s: SourceRank(rank=h.rank, score=round(h.score, 6))
                        for s, h in sorted(cand.sources.items())
                    },
                )
            )
        return out
