"""Inputs of the Phase 7 offline experiments, read from existing artefacts only.

Everything comes from what Phases 1-5 already produced: the cached hybrid candidate
sets (:func:`~src.ranking.candidates.load_cached_candidates` never retrieves or rebuilds),
the ESCI labels of the ``train`` / ``validation`` splits (``test`` is refused), the
deterministic query → simulated-user sessions and the SIMULATED interaction log.
Nothing is generated or written here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import (
    latent_brand_map,
    load_interactions,
    load_latent_preferences,
    read_manifest,
)
from src.ranking.candidates import CandidateSet, load_cached_candidates, load_labels, split_queries
from src.ranking.datasets import product_brand_lookup, sessions_for
from src.retrieval.evaluation import check_split
from src.utils.config import AppConfig

EVALUATION_SPLIT = "validation"
TRAINING_SPLIT = "train"


@dataclass
class SimulatedData:
    """The SIMULATED users' observable log, plus the latent brands used only for labels."""

    profiles: InteractionProfiles
    latent: pd.DataFrame
    latent_brands: dict[str, frozenset[str]]
    summary: dict[str, Any] | None


@dataclass
class LocaleInputs:
    """One locale's cached candidates, labels, sessions and candidate brands."""

    cset: CandidateSet
    labels: dict[int, dict[str, str]]
    sessions: dict[int, str]
    product_brands: dict[str, str | None]


def load_simulated_data(config: AppConfig) -> SimulatedData:
    """Read the Phase 5 simulated interaction files (read-only)."""
    pdir = config.personalization.interactions_dir
    _, interactions = load_interactions(pdir)
    latent = load_latent_preferences(pdir)
    return SimulatedData(
        InteractionProfiles(interactions),
        latent,
        latent_brand_map(latent),
        read_manifest(pdir).get("summary"),
    )


def training_queries(config: AppConfig, locale: str) -> pd.DataFrame:
    """The Phase 5 training sample of ``locale`` (same size, seed and stratification)."""
    return split_queries(
        config,
        TRAINING_SPLIT,
        locale,
        limit=config.ranking.train_queries_per_locale[locale],
        seed=config.project.random_seed,
    )


def load_locale_inputs(
    config: AppConfig,
    split: str,
    locale: str,
    latent: pd.DataFrame,
    *,
    progress: Callable[[str], None] | None = None,
) -> LocaleInputs:
    """Cached candidates and labels of ``split`` (train: the Phase 5 sample; validation: all)."""
    check_split(split)
    queries = (
        training_queries(config, locale)
        if split == TRAINING_SPLIT
        else split_queries(config, split, locale)
    )
    cset = load_cached_candidates(config, split, locale, queries, progress=progress)
    labels = load_labels(config, split, locale, cset.queries["query_id"])
    sessions = sessions_for(config, cset, latent)
    brands: Mapping[str, str | None] = {}
    if split == EVALUATION_SPLIT:  # brands of judged + candidate products (simulated labels)
        judged = {p for v in labels.values() for p in v}
        brands = product_brand_lookup(config, locale, judged | set(cset.candidates["product_id"]))
    return LocaleInputs(cset, labels, sessions, dict(brands))
