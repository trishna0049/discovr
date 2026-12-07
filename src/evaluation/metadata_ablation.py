"""Phase 1 decision A3: metadata ablation of the Amazon-metadata category features.

Question: does the sparse Amazon-metadata category information (us only: 26,437
products, about 2.2% of the us catalogue, have a category path) add ranking value?

Two configurations, everything else identical:

* ``categories_on`` — the Phase 5 setting (``ranking.use_metadata_categories: true``);
* ``categories_off`` — the same cached candidate sets with the category paths removed
  in memory. This is exactly what the existing "off" setting produces:
  ``product_has_category`` = 0 for every product (an *availability* indicator: "no
  metadata available", not "belongs to no category") and ``category_match`` /
  ``user_category_affinity`` missing (NaN). No product, candidate or query is removed,
  and the feature list and order do not change.

For each configuration, both rankers (model A and model B) are retrained on the same
Phase 5 training sample with the same parameters, seed and early-stopping split
(:func:`src.ranking.datasets.fit_rankers`), then evaluated on all validation queries
with the same candidates. ``on - off`` differences get paired bootstrap intervals, per
locale, on the real ESCI labels and, separately, on the SIMULATED preference target.
es and jp have no category data, so any difference there comes only from the shared
(all-locale) model being trained differently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from src.evaluation.ab_simulation import EXPERIMENT_METRICS, experiment_metrics
from src.evaluation.inputs import LocaleInputs, SimulatedData
from src.ranking.candidates import CandidateSet
from src.ranking.datasets import (
    TrainingData,
    fit_rankers,
    locale_training_data,
    stack_training_data,
)
from src.ranking.evaluation import per_query_metrics, score_systems
from src.ranking.features import category_leaf
from src.ranking.model import METADATA_CATEGORIES_KEY, RankerModel
from src.retrieval.hybrid_evaluation import paired_bootstrap
from src.utils.config import AppConfig

CONFIGURATIONS: dict[str, bool] = {"categories_off": False, "categories_on": True}
CATEGORY_FEATURES: tuple[str, ...] = (
    "category_match",
    "product_has_category",
    "user_category_affinity",
)
SYSTEMS: tuple[str, ...] = ("hybrid_rrf", "xgb_base", "xgb_personalized")
COMPARED: tuple[str, ...] = ("xgb_base", "xgb_personalized")  # RRF does not use categories


def with_categories(config: AppConfig, enabled: bool) -> AppConfig:
    """``config`` with the ranking stage's category setting made explicit."""
    return replace(config, ranking=replace(config.ranking, use_metadata_categories=enabled))


def mask_categories(cset: CandidateSet) -> CandidateSet:
    """A copy of ``cset`` whose products carry no category path (nothing else changes)."""
    products = cset.products.copy()
    products["categories"] = None
    manifest = {**cset.manifest, "categories_masked": True}
    return CandidateSet(cset.split, cset.locale, cset.candidates, cset.queries, products, manifest)


def configured_set(cset: CandidateSet, enabled: bool) -> CandidateSet:
    """The candidate set as seen by one configuration."""
    return cset if enabled else mask_categories(cset)


def _has_path(value: Any) -> bool:
    return category_leaf(value) is not None


def category_coverage(
    cset: CandidateSet, labels: Mapping[int, Mapping[str, str]] | None = None
) -> dict[str, Any]:
    """How much category information the candidates of one locale actually carry."""
    has_cat = dict(
        zip(cset.products["product_id"], map(_has_path, cset.products["categories"]), strict=True)
    )
    rows = cset.candidates[["query_id", "product_id"]]
    row_has = rows["product_id"].map(has_cat).fillna(False).to_numpy(dtype=bool)
    qcat = dict(
        zip(
            cset.queries["query_id"],
            [isinstance(c, str) for c in cset.queries["query_category"]],
            strict=True,
        )
    )
    row_qcat = rows["query_id"].map(qcat).fillna(False).to_numpy(dtype=bool)
    n_rows = len(rows)
    out: dict[str, Any] = {
        "products": len(has_cat),
        "products_with_category": int(sum(has_cat.values())),
        "candidate_rows": n_rows,
        "candidate_rows_with_category": int(row_has.sum()),
        "candidate_row_share_with_category": round(float(row_has.mean()), 4) if n_rows else None,
        "queries": len(qcat),
        "queries_with_query_category": int(sum(qcat.values())),
        "candidate_rows_with_category_match_defined": int((row_has & row_qcat).sum()),
    }
    if labels is not None:
        e_rows = [
            labels.get(int(q), {}).get(p) == "E"
            for q, p in zip(rows["query_id"], rows["product_id"], strict=True)
        ]
        e = np.asarray(e_rows, dtype=bool)
        out["exact_candidates"] = int(e.sum())
        out["exact_candidates_with_category"] = int((e & row_has).sum())
    return out


def query_subsets(cset: CandidateSet) -> dict[str, list[int]]:
    """Queries where the category features can matter at all (us), by query id."""
    has_cat = dict(
        zip(cset.products["product_id"], map(_has_path, cset.products["categories"]), strict=True)
    )
    rows = cset.candidates[["query_id", "product_id"]].assign(
        has=lambda f: f["product_id"].map(has_cat).fillna(False).astype(bool)
    )
    any_cat = rows.groupby("query_id")["has"].any()
    qcat = {
        int(q): isinstance(c, str)
        for q, c in zip(cset.queries["query_id"], cset.queries["query_category"], strict=True)
    }
    with_candidate = [int(q) for q, v in any_cat.items() if v]
    return {
        "with_categorised_candidate": with_candidate,
        "with_category_match_signal": [q for q in with_candidate if qcat.get(q)],
    }


# --------------------------------------------------------------------------- #
# Training and evaluation of one configuration
# --------------------------------------------------------------------------- #
def training_data(
    config: AppConfig,
    train_inputs: Mapping[str, LocaleInputs],
    simulated: SimulatedData,
    enabled: bool,
) -> TrainingData:
    """The Phase 5 training data of one configuration (all locales stacked)."""
    parts = [
        locale_training_data(
            config,
            configured_set(inputs.cset, enabled),
            inputs.labels,
            simulated.latent,
            simulated.latent_brands,
            simulated.profiles,
        )
        for inputs in train_inputs.values()
    ]
    return stack_training_data(parts)


def train_configuration(
    config: AppConfig,
    data: TrainingData,
    enabled: bool,
    *,
    seed: int | None = None,
) -> dict[str, RankerModel]:
    """Retrain models A and B for one configuration (``seed``: see ``fit_rankers``)."""
    models = fit_rankers(config, data, seed=seed)
    for model in models.values():
        model.metadata[METADATA_CATEGORIES_KEY] = enabled
    return models


def ndcg_by_scope(
    per_query_by_locale: Mapping[str, tuple[Mapping[str, Any], Sequence[int]]],
    label_set: str = "esci",
    systems: Sequence[str] = COMPARED,
) -> dict[str, dict[str, float | None]]:
    """Mean NDCG@10 per locale and pooled, per system (seed-replicate summaries)."""
    out: dict[str, dict[str, float | None]] = {}
    pooled: dict[str, list[float]] = {s: [] for s in systems}
    for loc, (rows, evaluated) in per_query_by_locale.items():
        out[loc] = {}
        for system in systems:
            values = [
                rows[label_set][system][q]["ndcg@10"]
                for q in evaluated
                if rows[label_set][system][q].get("ndcg@10") is not None
            ]
            pooled[system] += values
            out[loc][system] = round(float(np.mean(values)), 4) if values else None
    out["all"] = {s: round(float(np.mean(v)), 4) if v else None for s, v in pooled.items()}
    return out


def replicate_summary(
    replicates: Mapping[int, Mapping[str, Mapping[str, Mapping[str, float | None]]]],
) -> dict[str, Any]:
    """Across seeds: on - off NDCG@10 per scope and system (mean, min, max, sign counts).

    ``replicates[seed][configuration][scope][system]`` holds mean NDCG@10.
    """
    seeds = sorted(replicates)
    first = replicates[seeds[0]]["categories_on"]
    out: dict[str, Any] = {"seeds": seeds, "scopes": {}}
    for scope, systems in first.items():
        out["scopes"][scope] = {}
        for system in systems:
            diffs = [
                replicates[s]["categories_on"][scope][system]
                - replicates[s]["categories_off"][scope][system]
                for s in seeds
                if replicates[s]["categories_on"][scope][system] is not None
                and replicates[s]["categories_off"][scope][system] is not None
            ]
            on = [replicates[s]["categories_on"][scope][system] for s in seeds]
            off = [replicates[s]["categories_off"][scope][system] for s in seeds]
            out["scopes"][scope][system] = {
                "on_minus_off": [round(d, 4) for d in diffs],
                "mean_on_minus_off": round(float(np.mean(diffs)), 4) if diffs else None,
                "min_on_minus_off": round(float(np.min(diffs)), 4) if diffs else None,
                "max_on_minus_off": round(float(np.max(diffs)), 4) if diffs else None,
                "seeds_on_higher": int(sum(d > 0 for d in diffs)),
                "seeds_off_higher": int(sum(d < 0 for d in diffs)),
                "on_range": [min(on), max(on)] if None not in on else None,
                "off_range": [min(off), max(off)] if None not in off else None,
            }
    return out


def evaluate_configuration(
    config: AppConfig,
    inputs: LocaleInputs,
    simulated: SimulatedData,
    models: Mapping[str, RankerModel],
    enabled: bool,
) -> tuple[dict[str, dict[str, dict[int, dict]]], list[int]]:
    """Per-query metrics of every system under one configuration (one locale)."""
    cset = configured_set(inputs.cset, enabled)
    scored = score_systems(
        config, cset, inputs.sessions, simulated.profiles, models["base"], models["personalized"]
    )
    return per_query_metrics(
        config,
        cset,
        inputs.labels,
        inputs.sessions,
        simulated.latent_brands,
        inputs.product_brands,
        scored.orders,
        metric_fn=experiment_metrics,
    )


def _means(
    per_query: Mapping[int, Mapping[str, float | None]], qids: Sequence[int]
) -> dict[str, Any]:
    out: dict[str, Any] = {"queries": len(qids)}
    for m in EXPERIMENT_METRICS:
        values = [per_query[q][m] for q in qids if per_query[q].get(m) is not None]
        out[m] = round(float(np.mean(values)), 4) if values else None
    return out


def compare_configurations(
    on: Mapping[str, Mapping[str, Mapping[int, Mapping[str, float | None]]]],
    off: Mapping[str, Mapping[str, Mapping[int, Mapping[str, float | None]]]],
    subsets: Mapping[str, Sequence[int]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Means per configuration and paired ``on - off`` intervals, per query subset."""
    out: dict[str, Any] = {}
    for subset, qids in subsets.items():
        block: dict[str, Any] = {}
        for label_set in on:
            means = {
                "categories_on": {s: _means(on[label_set][s], qids) for s in SYSTEMS},
                "categories_off": {s: _means(off[label_set][s], qids) for s in SYSTEMS},
            }
            diffs: dict[str, Any] = {}
            for system in COMPARED:
                for m in EXPERIMENT_METRICS:
                    both = [
                        q
                        for q in qids
                        if on[label_set][system][q].get(m) is not None
                        and off[label_set][system][q].get(m) is not None
                    ]
                    diffs[f"{system}:{m}"] = paired_bootstrap(
                        [off[label_set][system][q][m] for q in both],
                        [on[label_set][system][q][m] for q in both],
                        resamples=resamples,
                        seed=seed,
                    )
            block[label_set] = {"means": means, "on_minus_off": diffs}
        out[subset] = {"queries": len(qids), "label_sets": block}
    return out


def category_feature_importance(models: Mapping[str, RankerModel]) -> dict[str, Any]:
    """Share of each model's total gain carried by the category features."""
    out: dict[str, Any] = {}
    for name, model in models.items():
        gains = model.metadata.get("feature_importance_gain", {})
        per = {f: gains.get(f, 0.0) for f in CATEGORY_FEATURES if f in model.feature_names}
        out[name] = {"features": per, "total_share": round(sum(per.values()), 6)}
    return out
