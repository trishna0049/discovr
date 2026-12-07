"""Ranking features for XGBRanker (fixed order, explicit missing values).

Two groups, kept separate so the effect of the SIMULATED interaction data is isolated.

**Base features** (model A and B) — real data only: Phase 4 retrieval output, the Phase 2
structured query and the catalogue.

==========================  ======================================================
``rrf_score``, ``rrf_rank``  Phase 4 fused score and rank
``n_sources``                source lists containing the product (1-4)
``bm25_score``, ``bm25_rank`` BM25 of the original query (NaN: not in the BM25 list)
``bm25_score_ratio``         BM25 score / the query's top BM25 score
``sem_score``, ``sem_rank``  cosine and rank of the original query (NaN: absent)
``sem_score_gap``            query's top cosine minus this cosine
``brand_match``              product brand is a query brand (NaN: no query brand or
                             product without brand)
``category_match``           query category (Phase 2, us) is in the product's Amazon
                             category path (NaN: no query or product category)
``attribute_match``          share of query attributes found in the title: more than
                             half of an attribute's analysed terms ("256gb" ->
                             256gb, 256, gb) occur in it (NaN: no attributes)
``title_term_overlap``       share of query terms found in the product title
``query_n_terms``            analysed query terms
``product_has_brand``        product has a real (non-placeholder) brand
``product_has_category``     product has an Amazon category (decision A3 indicator;
                             0 everywhere when metadata categories are disabled)
``title_n_terms``            analysed title terms
``doc_len``                  BM25 document length (title, brand, colour, bullets)
``locale_es``, ``locale_jp`` locale indicators (us is the reference)
==========================  ======================================================

**User / interaction features** (model B only) — from the SIMULATED interaction log
(:class:`InteractionProfiles`), never from latent preferences:

=============================  ===================================================
``user_log_interactions``      log1p(interactions) (NaN: no history)
``user_conversion_share``      add-to-cart + purchase share of weight (NaN: none)
``user_brand_affinity``        share of the user's weight on this brand (NaN: no
                               history or product without brand)
``user_top_brand_match``       product brand is the user's most-used brand
``user_category_affinity``     share of the user's weight on this product's leaf
                               category (NaN: no history or no category)
``user_product_log_weight``    log1p(user's weight on this product); 0 = never seen
``product_log_popularity``     log1p(all users' weight on the product) (NaN: never
                               interacted with = new product, *not* 0)
``brand_log_popularity``       log1p(all users' weight on the brand) (NaN: unseen)
=============================  ===================================================

No price feature: the catalogue has no price. Missing values are ``NaN``; XGBoost learns
a default branch for them, so "unknown" is never silently encoded as "zero".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.personalization.profiles import InteractionProfiles

BASE_FEATURES: tuple[str, ...] = (
    "rrf_score",
    "rrf_rank",
    "n_sources",
    "bm25_score",
    "bm25_rank",
    "bm25_score_ratio",
    "sem_score",
    "sem_rank",
    "sem_score_gap",
    "brand_match",
    "category_match",
    "attribute_match",
    "title_term_overlap",
    "query_n_terms",
    "product_has_brand",
    "product_has_category",
    "title_n_terms",
    "doc_len",
    "locale_es",
    "locale_jp",
)
USER_FEATURES: tuple[str, ...] = (
    "user_log_interactions",
    "user_conversion_share",
    "user_brand_affinity",
    "user_top_brand_match",
    "user_category_affinity",
    "user_product_log_weight",
    "product_log_popularity",
    "brand_log_popularity",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "base": BASE_FEATURES,
    "personalized": BASE_FEATURES + USER_FEATURES,
}
FEATURE_VERSION = "2"


def feature_names(feature_set: str) -> tuple[str, ...]:
    """Ordered feature names of ``feature_set`` (``base`` or ``personalized``)."""
    try:
        return FEATURE_SETS[feature_set]
    except KeyError:
        raise ValueError(
            f"unknown feature set {feature_set!r}; use {sorted(FEATURE_SETS)}"
        ) from None


def _attribute_found(terms: list[str], title: frozenset[str]) -> bool:
    """More than half of an attribute's analysed terms occur in the title terms."""
    return bool(terms) and sum(t in title for t in terms) / len(terms) > 0.5


def _nan(value: float | None) -> float:
    return np.nan if value is None else float(value)


def _seq(value: Any) -> list | None:
    """List-like cell (list / tuple / ndarray from Parquet) or None for missing."""
    return list(value) if isinstance(value, list | tuple | np.ndarray) else None


def category_leaf(categories: Any) -> str | None:
    """Leaf (most specific) category of a category path, or None."""
    path = _seq(categories)
    return path[-1] if path else None


class RankingFeatureBuilder:
    """Assemble the feature matrix for candidate rows of one locale.

    Args:
        feature_set: ``"base"`` or ``"personalized"``.
        profiles: interaction profiles (required for ``personalized``).
    """

    def __init__(self, feature_set: str, profiles: InteractionProfiles | None = None) -> None:
        self.feature_set = feature_set
        self.names = feature_names(feature_set)
        self.with_user = feature_set == "personalized"
        if self.with_user and profiles is None:
            raise ValueError("the personalized feature set needs interaction profiles")
        self.profiles = profiles

    def build(
        self,
        locale: str,
        candidates: pd.DataFrame,
        queries: pd.DataFrame,
        products: pd.DataFrame,
        sessions: Mapping[int, str | None] | None = None,
    ) -> pd.DataFrame:
        """Feature frame aligned row-by-row with ``candidates`` (columns = ``self.names``).

        ``sessions`` maps query_id to the (simulated) user id, ``None`` for anonymous.
        """
        frame = candidates.merge(queries, on="query_id", how="left", validate="many_to_one")
        frame = frame.merge(products, on="product_id", how="left", validate="many_to_one")
        if len(frame) != len(candidates):
            raise AssertionError("feature join changed the number of candidate rows")
        out = pd.DataFrame(index=candidates.index)
        for col in (
            "rrf_score",
            "rrf_rank",
            "n_sources",
            "bm25_score",
            "bm25_rank",
            "sem_score",
            "sem_rank",
            "doc_len",
            "title_n_terms",
        ):
            out[col] = frame[col].to_numpy(dtype=float)
        top_bm25 = frame["bm25_top_score"].to_numpy(dtype=float)
        bm25 = frame["bm25_score"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["bm25_score_ratio"] = np.where(top_bm25 > 0, bm25 / top_bm25, np.nan)
        out["sem_score_gap"] = frame["sem_top_score"].to_numpy(dtype=float) - frame[
            "sem_score"
        ].to_numpy(dtype=float)
        out["query_n_terms"] = [float(len(t)) for t in frame["query_terms"]]
        brand_match, cat_match, overlap, attr_match, has_cat = [], [], [], [], []
        title_cache: dict[str, frozenset[str]] = {}
        for pid, brand, qbrands, qcat, cats, qterms, attrs, tterms in zip(
            frame["product_id"],
            frame["brand_key"],
            frame["query_brand_keys"],
            frame["query_category"],
            frame["categories"],
            frame["query_terms"],
            frame["attribute_terms"],
            frame["title_terms"],
            strict=True,
        ):
            brand = brand if isinstance(brand, str) else None
            brand_match.append(
                np.nan if len(qbrands) == 0 or brand is None else float(brand in set(qbrands))
            )
            path = _seq(cats)
            has_cat.append(float(bool(path)))
            qcat = qcat if isinstance(qcat, str) else None
            cat_match.append(np.nan if qcat is None or not path else float(qcat in path))
            title = title_cache.get(pid)
            if title is None:
                title = frozenset(_seq(tterms) or ())
                title_cache[pid] = title
            overlap.append(sum(t in title for t in qterms) / len(qterms) if len(qterms) else np.nan)
            attr_match.append(
                sum(_attribute_found(a.split(), title) for a in attrs) / len(attrs)
                if len(attrs)
                else np.nan
            )
        out["brand_match"] = brand_match
        out["category_match"] = cat_match
        out["attribute_match"] = attr_match
        out["title_term_overlap"] = overlap
        out["product_has_brand"] = frame["brand_key"].notna().astype(float).to_numpy()
        out["product_has_category"] = has_cat
        out["locale_es"] = float(locale == "es")
        out["locale_jp"] = float(locale == "jp")
        if self.with_user:
            self._user_features(out, frame, locale, sessions or {})
        return out[list(self.names)].astype(np.float32)

    def _user_features(
        self,
        out: pd.DataFrame,
        frame: pd.DataFrame,
        locale: str,
        sessions: Mapping[int, str | None],
    ) -> None:
        profiles = self.profiles
        assert profiles is not None
        n = len(frame)
        cols: dict[str, Any] = {name: np.full(n, np.nan) for name in USER_FEATURES}
        product_pop: dict[str, float] = {}
        brand_pop: dict[str | None, float] = {}
        for i, (qid, pid, brand, cats) in enumerate(
            zip(
                frame["query_id"],
                frame["product_id"],
                frame["brand_key"],
                frame["categories"],
                strict=True,
            )
        ):
            brand = brand if isinstance(brand, str) else None
            if pid not in product_pop:
                product_pop[pid] = _nan(profiles.product_popularity(locale, pid))
            cols["product_log_popularity"][i] = product_pop[pid]
            if brand not in brand_pop:
                brand_pop[brand] = _nan(profiles.brand_popularity(locale, brand))
            cols["brand_log_popularity"][i] = brand_pop[brand]
            user = profiles.user(sessions.get(int(qid)))
            if user is None:  # cold start: user features stay missing
                continue
            cols["user_log_interactions"][i] = math.log1p(user.n_interactions)
            cols["user_conversion_share"][i] = user.conversion_share
            cols["user_product_log_weight"][i] = math.log1p(user.product_weights.get(pid, 0.0))
            if brand is not None:
                cols["user_brand_affinity"][i] = _nan(user.brand_affinity(brand))
                cols["user_top_brand_match"][i] = float(brand == user.top_brand)
            cols["user_category_affinity"][i] = _nan(user.category_affinity(category_leaf(cats)))
        for name, values in cols.items():
            out[name] = values
