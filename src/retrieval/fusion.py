"""Reciprocal Rank Fusion (RRF) of ranked candidate lists.

For candidate lists ``L_1 … L_m`` (each ordered best-first, ranks starting at 1)::

    RRF(d) = Σ_i  w_i / (k + rank_i(d))      over the lists that contain d

with ``k = hybrid.rrf_k`` (default 60, Cormack et al. 2009) and source weights
``w_i`` (all 1.0 by default: plain, unweighted RRF). Only **ranks** are fused; the raw
BM25 and cosine scores are on unrelated scales and are kept only as provenance.

Determinism and deduplication:

* a candidate is identified by ``(product_id, locale)``; within one list only its
  first (best) occurrence counts;
* ties on the fused score are broken by the best rank in any list, then by the
  number of lists containing the candidate (more first), then by ``product_id`` —
  so the output never depends on dict or input order;
* every candidate keeps the rank and raw score it had in each source list.

The module has no I/O and no model dependencies, so a learning-to-rank stage can
consume :class:`FusedCandidate` lists (per-source ranks/scores as features) later.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

BM25_ORIGINAL = "bm25_original"
BM25_CORRECTED = "bm25_corrected"
SEMANTIC_ORIGINAL = "semantic_original"
SEMANTIC_CORRECTED = "semantic_corrected"
SOURCES = (BM25_ORIGINAL, BM25_CORRECTED, SEMANTIC_ORIGINAL, SEMANTIC_CORRECTED)


@dataclass(frozen=True)
class RankedList:
    """One retriever's ranked candidates for one query variant."""

    source: str
    locale: str
    product_ids: Sequence[str]
    scores: Sequence[float]
    query_text: str = ""

    def __post_init__(self) -> None:
        if len(self.product_ids) != len(self.scores):
            raise ValueError(
                f"{self.source}: {len(self.product_ids)} ids, {len(self.scores)} scores"
            )


@dataclass(frozen=True)
class SourceHit:
    """A candidate's position in one source list."""

    rank: int  # 1-based
    score: float  # raw retriever score (BM25 or cosine); provenance only


@dataclass(frozen=True)
class FusedCandidate:
    """A deduplicated candidate with its fused score and per-source provenance."""

    product_id: str
    locale: str
    rrf_score: float
    sources: dict[str, SourceHit] = field(default_factory=dict)

    @property
    def best_rank(self) -> int:
        """Best (lowest) rank over all source lists."""
        return min(hit.rank for hit in self.sources.values())


def rrf_contribution(rank: int, k: float, weight: float = 1.0) -> float:
    """``weight / (k + rank)`` for a 1-based ``rank``."""
    if rank < 1:
        raise ValueError("ranks start at 1")
    return weight / (k + rank)


def reciprocal_rank_fusion(
    lists: Sequence[RankedList],
    *,
    k: float = 60.0,
    weights: Mapping[str, float] | None = None,
    depth: int | None = None,
    top_n: int | None = None,
) -> list[FusedCandidate]:
    """Fuse ``lists`` with (weighted) RRF; see the module docstring for tie-breaking.

    Args:
        lists: ranked lists, best first; an empty list contributes nothing.
        k: RRF constant (>= 0).
        weights: per-source weight (default 1.0 for every source). A source with
            weight 0 adds nothing to the score but is still recorded as provenance.
        depth: only the first ``depth`` entries of each list are fused.
        top_n: number of fused candidates to return (default: all).
    """
    if k < 0:
        raise ValueError("rrf k must be >= 0")
    sources = [lst.source for lst in lists]
    if len(set(sources)) != len(sources):
        raise ValueError(f"duplicate source names in {sources}")
    weights = weights or {}
    fused: dict[tuple[str, str], dict[str, SourceHit]] = {}
    totals: dict[tuple[str, str], float] = {}
    for lst in lists:
        weight = float(weights.get(lst.source, 1.0))
        if weight < 0:
            raise ValueError(f"negative weight for {lst.source}")
        limit = len(lst.product_ids) if depth is None else min(depth, len(lst.product_ids))
        rank = 0
        seen: set[str] = set()
        for i in range(limit):
            pid = lst.product_ids[i]
            if pid in seen:  # duplicate inside one list: keep the best occurrence
                continue
            seen.add(pid)
            rank += 1
            key = (pid, lst.locale)
            fused.setdefault(key, {})[lst.source] = SourceHit(rank, float(lst.scores[i]))
            totals[key] = totals.get(key, 0.0) + rrf_contribution(rank, k, weight)
    candidates = [
        FusedCandidate(pid, loc, totals[(pid, loc)], hits) for (pid, loc), hits in fused.items()
    ]
    candidates.sort(key=lambda c: (-c.rrf_score, c.best_rank, -len(c.sources), c.product_id))
    return candidates if top_n is None else candidates[:top_n]
