"""Assemble ranking datasets: sessions, label vectors and product brands.

Shared by training (train split) and evaluation (validation split) so both build
sessions and targets the same way.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.personalization.simulation import assign_sessions, preference_gains
from src.ranking.candidates import CandidateSet
from src.retrieval.index import locale_dir
from src.utils.config import AppConfig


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
