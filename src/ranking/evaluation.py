"""Validation evaluation of hybrid RRF vs XGBRanker (base / personalised).

Every system re-orders the **same** candidate set of a query (the Phase 4 hybrid top
``hybrid.output_depth``), so differences come from ordering only.

Systems:

* ``hybrid_rrf`` — Phase 4 RRF order (baseline and fallback);
* ``xgb_base`` — XGBRanker on base features (real data only), trained on ESCI gains;
* ``xgb_personalized`` — the deployed policy: personalised XGBRanker (base + simulated
  interaction features, trained on the simulated preference target) for users with at
  least ``min_history_interactions`` interactions, ``xgb_base`` otherwise.

Two label sets, never pooled:

* ``esci`` — **real** ESCI judgements (E 1.0, S 0.1, C 0.01, I 0.0; unjudged 0). These
  are not user-specific, so they cannot show genuine personalisation gains.
* ``simulated_preference`` — the ESCI gain x ``preference_gain_multiplier`` when the
  product's brand is a latent brand of the session's SIMULATED user (computed by
  :func:`~src.personalization.simulation.preference_gain_map`, the same definition as
  the training target). This measures
  whether the ranker recovers a simulated preference signal; it says nothing about
  real users.

Metrics: NDCG@10, MRR@10, Recall@10, Hit rate@10. Binary metrics use relevant = E in
both label sets, so MRR, Recall and Hit rate are identical across them; only NDCG,
which uses the graded gains, differs. Unjudged products count as non-relevant, so values
are lower bounds. Only the validation split is used.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import history_segment, preference_gain_map
from src.ranking.candidates import CandidateSet
from src.ranking.features import RankingFeatureBuilder
from src.ranking.model import RankerModel
from src.retrieval.evaluation import (
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.retrieval.hybrid_evaluation import paired_bootstrap
from src.utils.config import USER_SEGMENTS, AppConfig

SYSTEMS = ("hybrid_rrf", "xgb_base", "xgb_personalized")
LABEL_SETS = ("esci", "simulated_preference")
METRICS = ("ndcg@10", "mrr@10", "recall@10", "hit_rate@10")
COMPARISONS = (
    ("xgb_base", "hybrid_rrf"),
    ("xgb_personalized", "hybrid_rrf"),
    ("xgb_personalized", "xgb_base"),
)


def ranking_metrics(
    ranked: Sequence[str], gains: Mapping[str, float], relevant: set[str]
) -> dict[str, float | None]:
    """Phase 5 metric set for one ranked list (``None`` where undefined)."""
    return {
        "ndcg@10": ndcg_at_k(ranked, gains, 10),
        "mrr@10": reciprocal_rank_at_k(ranked, relevant, 10),
        "recall@10": recall_at_k(ranked, relevant, 10),
        "hit_rate@10": hit_at_k(ranked, relevant, 10),
    }


def mean_metrics(rows: Sequence[Mapping[str, float | None]]) -> dict[str, Any]:
    """Mean of each metric over the queries where it is defined."""
    out: dict[str, Any] = {"queries": len(rows)}
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        out[name] = round(float(np.mean(values)), 4) if values else None
    return out


def _orders(frame: pd.DataFrame, score_col: str | None) -> dict[int, list[str]]:
    """query_id -> product ids ordered by score desc (ties by RRF rank), or RRF order."""
    if score_col is None:
        cols, asc = ["query_id", "rrf_rank"], [True, True]
    else:
        cols, asc = ["query_id", score_col, "rrf_rank"], [True, False, True]
    ordered = frame.sort_values(cols, ascending=asc, kind="stable")
    return {int(q): g.tolist() for q, g in ordered.groupby("query_id", sort=False)["product_id"]}


@dataclass
class ScoredSystems:
    """Every system's order of one locale's candidates (shared by Phase 5 and Phase 7).

    ``frame`` holds the candidate rows with the ``base``, ``pers`` and deployed-policy
    (``policy``) scores; ``orders[system][query_id]`` the ranked product ids; ``history``
    the session user's interaction count per query.
    """

    frame: pd.DataFrame
    personalized_features: pd.DataFrame
    orders: dict[str, dict[int, list[str]]]
    history: dict[int, int]
    timing_s: dict[str, float]


def score_systems(
    config: AppConfig,
    cset: CandidateSet,
    sessions: Mapping[int, str],
    profiles: InteractionProfiles,
    base_model: RankerModel,
    personalized_model: RankerModel,
) -> ScoredSystems:
    """Score the candidate set with both models and order it under every system."""
    pcfg = config.personalization
    locale = cset.locale
    t0 = time.perf_counter()
    base_x = RankingFeatureBuilder("base").build(
        locale, cset.candidates, cset.queries, cset.products, sessions
    )
    pers_x = RankingFeatureBuilder("personalized", profiles).build(
        locale, cset.candidates, cset.queries, cset.products, sessions
    )
    t1 = time.perf_counter()
    frame = cset.candidates[["query_id", "product_id", "rrf_rank"]].copy()
    frame["base"] = base_model.predict(base_x)
    frame["pers"] = personalized_model.predict(pers_x)
    t2 = time.perf_counter()
    history = {q: profiles.n_interactions(u) for q, u in sessions.items()}
    use_pers = frame["query_id"].map(
        lambda q: history.get(int(q), 0) >= pcfg.min_history_interactions
    )
    frame["policy"] = np.where(use_pers.to_numpy(), frame["pers"], frame["base"])
    orders = {
        "hybrid_rrf": _orders(frame, None),
        "xgb_base": _orders(frame, "base"),
        "xgb_personalized": _orders(frame, "policy"),
    }
    return ScoredSystems(
        frame,
        pers_x,
        orders,
        history,
        {"features": round(t1 - t0, 2), "prediction": round(t2 - t1, 2)},
    )


MetricFn = Callable[[Sequence[str], Mapping[str, float], set[str]], dict[str, float | None]]


def per_query_metrics(
    config: AppConfig,
    cset: CandidateSet,
    labels: Mapping[int, Mapping[str, str]],
    sessions: Mapping[int, str],
    latent_brands: Mapping[str, frozenset[str]],
    product_brands: Mapping[str, str | None],
    orders: Mapping[str, Mapping[int, list[str]]],
    *,
    metric_fn: MetricFn = ranking_metrics,
) -> tuple[dict[str, dict[str, dict[int, dict]]], list[int]]:
    """``metrics[label_set][system][query_id]`` and the evaluated (labelled) query ids.

    Both label sets are built per query exactly as in Phase 5: real ESCI gains, and the
    simulated preference target of the session's SIMULATED user (evaluation only).
    """
    pcfg = config.personalization
    gains_map = config.preprocessing.relevance_gains
    systems = tuple(orders)
    per_query: dict[str, dict[str, dict[int, dict]]] = {
        ls: {s: {} for s in systems} for ls in LABEL_SETS
    }
    evaluated = [int(q) for q in cset.queries["query_id"] if labels.get(int(q))]
    for qid in evaluated:
        judged = labels[qid]
        user = sessions.get(qid)
        relevant = {p for p, lab in judged.items() if lab == "E"}
        esci = {p: gains_map[lab] for p, lab in judged.items()}
        prefs = latent_brands.get(user, frozenset()) if user else frozenset()
        sim = preference_gain_map(esci, product_brands, prefs, pcfg.preference_gain_multiplier)
        for system in systems:
            ranked = orders[system].get(qid, [])
            per_query["esci"][system][qid] = metric_fn(ranked, esci, relevant)
            per_query["simulated_preference"][system][qid] = metric_fn(ranked, sim, relevant)
    return per_query, evaluated


def evaluate_locale(
    config: AppConfig,
    cset: CandidateSet,
    labels: Mapping[int, Mapping[str, str]],
    sessions: Mapping[int, str],
    latent_brands: Mapping[str, frozenset[str]],
    product_brands: Mapping[str, str | None],
    profiles: InteractionProfiles,
    base_model: RankerModel,
    personalized_model: RankerModel,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Metrics of every system on both label sets for one locale (validation)."""
    pcfg = config.personalization
    locale = cset.locale
    t0 = time.perf_counter()
    scored = score_systems(config, cset, sessions, profiles, base_model, personalized_model)
    frame, pers_x, orders, history = (
        scored.frame,
        scored.personalized_features,
        scored.orders,
        scored.history,
    )
    t2 = time.perf_counter()
    per_query, evaluated = per_query_metrics(
        config, cset, labels, sessions, latent_brands, product_brands, orders
    )
    segments = {q: history_segment(history.get(q, 0), pcfg) for q in evaluated}
    t3 = time.perf_counter()

    result: dict[str, Any] = {
        "queries": len(cset.queries),
        "evaluated_queries": len(evaluated),
        "candidates": len(cset.candidates),
        "candidates_per_query_mean": round(len(cset.candidates) / max(1, len(cset.queries)), 2),
        "sessions_by_segment": {
            s: sum(1 for q in evaluated if segments[q] == s) for s in USER_SEGMENTS
        },
        "personalised_policy_queries": sum(
            1 for q in evaluated if history.get(q, 0) >= pcfg.min_history_interactions
        ),
        "timing_s": {**scored.timing_s, "metrics": round(t3 - t2, 2)},
        "label_sets": {},
    }
    resamples = config.ranking.evaluation.bootstrap_resamples
    seed = config.project.random_seed
    for ls in LABEL_SETS:
        block: dict[str, Any] = {"overall": {}, "by_segment": {}, "comparisons": {}}
        for system in SYSTEMS:
            block["overall"][system] = mean_metrics(list(per_query[ls][system].values()))
            block["by_segment"][system] = {
                seg: mean_metrics(
                    [m for q, m in per_query[ls][system].items() if segments[q] == seg]
                )
                for seg in USER_SEGMENTS
            }
        for treat, ctrl in COMPARISONS:
            for metric in ("ndcg@10", "mrr@10"):
                qs = [
                    q
                    for q in evaluated
                    if per_query[ls][treat][q][metric] is not None
                    and per_query[ls][ctrl][q][metric] is not None
                ]
                block["comparisons"][f"{treat}_minus_{ctrl}:{metric}"] = paired_bootstrap(
                    [per_query[ls][ctrl][q][metric] for q in qs],
                    [per_query[ls][treat][q][metric] for q in qs],
                    resamples=resamples,
                    seed=seed,
                )
        result["label_sets"][ls] = block
    result["new_products"] = new_product_check(frame, pers_x, labels, orders, evaluated)
    if progress:
        progress(f"{locale}: evaluated {len(evaluated):,} queries in {t3 - t0:.0f} s")
    return result


def new_product_check(
    frame: pd.DataFrame,
    pers_x: pd.DataFrame,
    labels: Mapping[int, Mapping[str, str]],
    orders: Mapping[str, Mapping[int, list[str]]],
    evaluated: Sequence[int],
) -> dict[str, Any]:
    """Are products without interaction history (new products) pushed down?

    Reports the share of candidates without any simulated interaction and, for
    E-labelled candidates, the mean rank of new vs known products under each system.
    """
    is_new = pers_x["product_log_popularity"].isna().to_numpy()
    new_keys = set(
        zip(
            frame["query_id"].to_numpy()[is_new],
            frame["product_id"].to_numpy()[is_new],
            strict=True,
        )
    )
    out: dict[str, Any] = {
        "candidate_share_new": round(float(is_new.mean()), 4) if len(is_new) else None
    }
    for system, by_query in orders.items():
        ranks: dict[str, list[int]] = {"new": [], "known": []}
        for q in evaluated:
            judged = labels.get(q, {})
            for r, pid in enumerate(by_query.get(q, []), 1):
                if judged.get(pid) == "E":
                    ranks["new" if (q, pid) in new_keys else "known"].append(r)
        out[system] = {
            f"mean_rank_E_{k}": round(float(np.mean(v)), 2) if v else None for k, v in ranks.items()
        } | {f"n_E_{k}": len(v) for k, v in ranks.items()}
    return out


def reranking_latency(
    cset: CandidateSet,
    sessions: Mapping[int, str],
    profiles: InteractionProfiles,
    models: Mapping[str, RankerModel],
    n_queries: int,
    seed: int,
) -> dict[str, Any]:
    """Per-query feature building + scoring time (ms, p50 / p95), one query at a time."""
    qids = cset.queries["query_id"].to_numpy()
    if n_queries <= 0 or len(qids) == 0:
        return {}
    rng = np.random.default_rng([seed, 13])
    sample = rng.choice(qids, size=min(n_queries, len(qids)), replace=False)
    builders = {
        "base": RankingFeatureBuilder("base"),
        "personalized": RankingFeatureBuilder("personalized", profiles),
    }
    times: dict[str, list[float]] = {name: [] for name in models}
    groups = dict(tuple(cset.candidates.groupby("query_id", sort=False)))
    for qid in sample:
        cand = groups.get(int(qid))
        if cand is None:
            continue
        query = cset.queries[cset.queries["query_id"] == qid]
        prods = cset.products[cset.products["product_id"].isin(cand["product_id"])]
        for name, model in models.items():
            start = time.perf_counter()
            x = builders[name].build(cset.locale, cand, query, prods, sessions)
            model.predict(x)
            times[name].append(1000 * (time.perf_counter() - start))
    return {
        name: {
            "queries": len(v),
            "p50_ms": round(float(np.percentile(v, 50)), 3),
            "p95_ms": round(float(np.percentile(v, 95)), 3),
        }
        for name, v in times.items()
        if v
    }
