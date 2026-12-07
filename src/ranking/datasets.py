"""Assemble ranking datasets: sessions, label vectors, product brands, training data.

Shared by training (train split) and evaluation (validation split) so both build
sessions and targets the same way. :func:`locale_training_data`, :func:`stack_training_data`
and :func:`fit_rankers` are used by ``scripts/train_ranker.py`` and by the Phase 7
metadata ablation, so both train on identically built data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import assign_sessions, history_segment, preference_gains
from src.ranking.candidates import CandidateSet
from src.ranking.features import RankingFeatureBuilder
from src.ranking.model import RankerModel, train_ranker
from src.retrieval.index import locale_dir
from src.utils.config import USER_SEGMENTS, AppConfig


def candidate_brands(cset: CandidateSet) -> dict[int, list[str | None]]:
    """query_id -> brand keys of its candidates in RRF order (retrieval output only)."""
    frame = cset.candidates[["query_id", "product_id", "rrf_rank"]].merge(
        cset.products[["product_id", "brand_key"]], on="product_id", how="left"
    )
    frame = frame.sort_values(["query_id", "rrf_rank"], kind="stable")
    return {
        int(q): [b if isinstance(b, str) else None for b in g]
        for q, g in frame.groupby("query_id", sort=False)["brand_key"]
    }


def sessions_for(config: AppConfig, cset: CandidateSet, latent: pd.DataFrame) -> dict[int, str]:
    """Simulated user of every query in ``cset`` (deterministic per query)."""
    return assign_sessions(
        config.personalization,
        cset.locale,
        cset.queries["query_id"].tolist(),
        candidate_brands(cset),
        latent,
        config.project.random_seed,
    )


def esci_gains(
    cset: CandidateSet, labels: Mapping[int, Mapping[str, str]], gains: Mapping[str, float]
) -> np.ndarray:
    """ESCI gain of every candidate row (unjudged products: 0)."""
    return np.fromiter(
        (
            gains.get(labels.get(int(q), {}).get(p, ""), 0.0)
            for q, p in zip(cset.candidates["query_id"], cset.candidates["product_id"], strict=True)
        ),
        dtype=np.float32,
        count=len(cset.candidates),
    )


def simulated_gains(
    cset: CandidateSet,
    esci: np.ndarray,
    sessions: Mapping[int, str],
    latent_brands: Mapping[str, frozenset[str]],
    multiplier: float,
) -> np.ndarray:
    """Simulated preference target of every candidate row (see ``preference_gains``)."""
    brands = cset.candidates[["product_id"]].merge(
        cset.products[["product_id", "brand_key"]], on="product_id", how="left"
    )["brand_key"]
    session_brands = [
        latent_brands.get(sessions.get(int(q), ""), frozenset())
        for q in cset.candidates["query_id"]
    ]
    return preference_gains(
        esci,
        [b if isinstance(b, str) else None for b in brands],
        session_brands,
        multiplier,
    ).astype(np.float32)


# --------------------------------------------------------------------------- #
# Training data (shared by scripts/train_ranker.py and the Phase 7 metadata ablation)
# --------------------------------------------------------------------------- #
RANKER_TARGETS: dict[str, str] = {
    "base": "esci_gain",
    "personalized": "simulated_preference_gain",
}


@dataclass
class TrainingData:
    """Feature matrices, targets and query groups of the training queries."""

    base: pd.DataFrame
    personalized: pd.DataFrame
    y_esci: np.ndarray
    y_sim: np.ndarray
    qids: np.ndarray
    info: dict[str, dict[str, Any]] = field(default_factory=dict)


def locale_training_data(
    config: AppConfig,
    cset: CandidateSet,
    labels: Mapping[int, Mapping[str, str]],
    latent: pd.DataFrame,
    latent_brands: Mapping[str, frozenset[str]],
    profiles: InteractionProfiles,
) -> TrainingData:
    """Features, both targets and a data summary for one locale's training candidates."""
    locale = cset.locale
    sessions = sessions_for(config, cset, latent)
    base_x = RankingFeatureBuilder("base").build(
        locale, cset.candidates, cset.queries, cset.products, sessions
    )
    pers_x = RankingFeatureBuilder("personalized", profiles).build(
        locale, cset.candidates, cset.queries, cset.products, sessions
    )
    y = esci_gains(cset, labels, config.preprocessing.relevance_gains)
    y_sim = simulated_gains(
        cset, y, sessions, latent_brands, config.personalization.preference_gain_multiplier
    )
    segs = [
        history_segment(profiles.n_interactions(u), config.personalization)
        for u in sessions.values()
    ]
    info = {
        "queries": len(cset.queries),
        "queries_with_labels": int(sum(1 for q in cset.queries["query_id"] if labels.get(int(q)))),
        "candidate_rows": len(cset.candidates),
        "rows_with_positive_esci_gain": int((y > 0).sum()),
        "rows_with_preference_boost": int((y_sim > y).sum()),
        "sessions_by_segment": {s: segs.count(s) for s in USER_SEGMENTS},
        "judged_candidates_share": round(
            float(
                np.mean(
                    [
                        p in labels.get(int(q), {})
                        for q, p in zip(
                            cset.candidates["query_id"],
                            cset.candidates["product_id"],
                            strict=True,
                        )
                    ]
                )
            ),
            4,
        ),
    }
    return TrainingData(
        base_x, pers_x, y, y_sim, cset.candidates["query_id"].to_numpy(), {locale: info}
    )


def stack_training_data(parts: Sequence[TrainingData]) -> TrainingData:
    """Concatenate per-locale training data; query ids must not repeat across locales."""
    qids = np.concatenate([p.qids for p in parts])
    if len(np.unique(qids)) != sum(len(np.unique(p.qids)) for p in parts):
        raise RuntimeError("query ids overlap between locales; groups would merge")
    info: dict[str, dict[str, Any]] = {}
    for p in parts:
        info.update(p.info)
    return TrainingData(
        pd.concat([p.base for p in parts], ignore_index=True),
        pd.concat([p.personalized for p in parts], ignore_index=True),
        np.concatenate([p.y_esci for p in parts]),
        np.concatenate([p.y_sim for p in parts]),
        qids,
        info,
    )


def fit_rankers(
    config: AppConfig,
    data: TrainingData,
    *,
    seed: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, RankerModel]:
    """Train the ``base`` (ESCI target) and ``personalized`` (simulated target) rankers.

    Parameters and early-stopping share as configured in ``ranking``. ``seed`` (default:
    ``project.random_seed``) sets XGBoost's random state and the early-stopping query
    split only; the training data itself does not depend on it. Each model's metadata
    records its ``target``.
    """
    seed = config.project.random_seed if seed is None else seed
    models: dict[str, RankerModel] = {}
    for name, x, y in (
        ("base", data.base, data.y_esci),
        ("personalized", data.personalized, data.y_sim),
    ):
        if progress:
            progress(f"Training {name} ranker on {len(x):,} rows ({x.shape[1]} features)...")
        model = train_ranker(
            x,
            y,
            data.qids,
            feature_set=name,
            params=config.ranking.xgboost,
            seed=seed,
            early_stopping_fraction=config.ranking.early_stopping_fraction,
        )
        model.metadata["target"] = RANKER_TARGETS[name]
        models[name] = model
    return models


def product_brand_lookup(
    config: AppConfig, locale: str, product_ids: Iterable[str]
) -> dict[str, str | None]:
    """Brand key of ``product_ids`` from the Phase 3 BM25 document table (read only)."""
    docs = pq.read_table(
        locale_dir(config, locale) / "docs.parquet", columns=["product_id", "brand_key"]
    )
    wanted = pa.array(sorted(set(product_ids)), type=pa.string())
    rows = docs.filter(pc.is_in(docs["product_id"], value_set=wanted))
    return dict(zip(rows["product_id"].to_pylist(), rows["brand_key"].to_pylist(), strict=True))
