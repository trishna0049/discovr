"""Phase 1 decision A3 metadata ablation: category features on vs off (Phase 7).

Usage (project root; after the Phase 5 scripts)::

    python scripts/run_metadata_ablation.py
    python scripts/run_metadata_ablation.py --no-mlflow

1. Load the cached Phase 5 training and validation candidates (never retrieves; the
   cache was built with categories on, so "off" removes them in memory).
2. For ``categories_off`` and ``categories_on``: retrain model A and model B on the same
   training sample with the same parameters and seed, and save them under
   ``models/experiments/metadata_ablation/<configuration>/`` (the Phase 5 models in
   ``models/ranking/`` are not touched).
3. Evaluate both configurations on all validation queries with the same candidates and
   report ``on - off`` with paired bootstrap intervals, per locale and pooled, on the
   real ESCI labels and, separately, the SIMULATED preference target.

Writes ``reports/experiments/metadata_ablation.json`` and
``metadata_ablation_report.md`` and logs them to the local MLflow store. The official
test split is never read; the Phase 5 reports are not modified.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import pyarrow.parquet as pq

from src.data.reporting import utc_timestamp, write_json, write_text
from src.evaluation.inputs import (
    EVALUATION_SPLIT,
    TRAINING_SPLIT,
    load_locale_inputs,
    load_simulated_data,
)
from src.evaluation.metadata_ablation import (
    CATEGORY_FEATURES,
    CONFIGURATIONS,
    category_coverage,
    category_feature_importance,
    compare_configurations,
    evaluate_configuration,
    ndcg_by_scope,
    query_subsets,
    replicate_summary,
    train_configuration,
    training_data,
    with_categories,
)
from src.evaluation.report import render_ablation_report
from src.experiments.tracking import ExperimentTracker, reproducibility_tags
from src.personalization.simulation import SYNTHETIC_NOTICE
from src.ranking.candidates import load_product_categories
from src.ranking.model import RankerModel
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

ABLATION_DIR = "metadata_ablation"


def main(argv: list[str] | None = None) -> int:
    """Train, evaluate and report both configurations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    args = parser.parse_args(argv)
    # The cached candidates were built with categories on; "off" is applied in memory.
    config = with_categories(get_config(), True)
    setup_logging(config.logging)
    log = get_logger("run_metadata_ablation")
    seed = config.project.random_seed
    set_seed(seed)
    start = time.perf_counter()
    locales = list(config.retrieval.locales)
    resamples = config.experiments.bootstrap_resamples
    models_dir = config.experiments.models_dir / ABLATION_DIR
    replicate_seeds = [s for s in config.experiments.metadata_ablation.replicate_seeds if s != seed]
    simulated = load_simulated_data(config)
    tracker = ExperimentTracker(
        config.mlflow,
        "metadata-ablation",
        enabled=config.mlflow.enabled and not args.no_mlflow,
        tags=reproducibility_tags(config.config_path, config.paths.project_root),
    )
    evaluation: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "split": EVALUATION_SPLIT,
        "training_split": TRAINING_SPLIT,
        "synthetic_notice": SYNTHETIC_NOTICE,
        "relevance_gains": config.preprocessing.relevance_gains,
        "candidate_depth": config.hybrid.output_depth,
        "models_dir": models_dir.relative_to(config.paths.project_root).as_posix(),
        "configurations": {
            name: {"use_metadata_categories": enabled} for name, enabled in CONFIGURATIONS.items()
        },
        "category_features": list(CATEGORY_FEATURES),
        "catalogue": _catalogue_coverage(config),
        "bootstrap": {"resamples": resamples, "seed": seed},
        "coverage": {},
        "training": {},
        "reproducibility": {},
        "results": {},
    }

    with tracker.run(f"metadata-ablation {evaluation['generated_at']}"):
        tracker.log_params(
            {
                "split": EVALUATION_SPLIT,
                "training_split": TRAINING_SPLIT,
                "locales": locales,
                "seed": seed,
                "replicate_seeds": replicate_seeds,
                "bootstrap_resamples": resamples,
                "candidate_depth": config.hybrid.output_depth,
                "train_queries_per_locale": config.ranking.train_queries_per_locale,
                "xgboost": config.ranking.xgboost,
                "early_stopping_fraction": config.ranking.early_stopping_fraction,
                "category_features": list(CATEGORY_FEATURES),
                "allowed_locales": config.experiments.metadata_enrichment.allowed_locales,
            }
        )
        train = {
            loc: load_locale_inputs(
                config, TRAINING_SPLIT, loc, simulated.latent, progress=log.info
            )
            for loc in locales
        }
        valid = {
            loc: load_locale_inputs(
                config, EVALUATION_SPLIT, loc, simulated.latent, progress=log.info
            )
            for loc in locales
        }
        for loc in locales:
            evaluation["coverage"][loc] = {
                TRAINING_SPLIT: category_coverage(train[loc].cset, train[loc].labels),
                EVALUATION_SPLIT: category_coverage(valid[loc].cset, valid[loc].labels),
            }

        per_query: dict[str, dict[str, Any]] = {}
        replicates: dict[int, dict[str, Any]] = {s: {} for s in replicate_seeds}
        phase5 = {n: RankerModel.load(config.ranking.dir / n) for n in ("base", "personalized")}
        for name, enabled in CONFIGURATIONS.items():
            with tracker.run(name, nested=True, tags={"configuration": name}):
                data = training_data(config, train, simulated, enabled)
                models = train_configuration(config, data, enabled)
                for model_name, model in models.items():
                    model.metadata.update(
                        ablation_configuration=name,
                        trained_at=utc_timestamp(),
                        split=TRAINING_SPLIT,
                        training_data=data.info,
                    )
                    if model_name == "personalized":
                        model.metadata["synthetic_notice"] = SYNTHETIC_NOTICE
                    model.save(models_dir / name / model_name)
                importance = category_feature_importance(models)
                evaluation["training"][name] = {
                    "models": {
                        n: {
                            "training": m.metadata["training"],
                            "model_sha256": m.metadata["model_sha256"],
                            "feature_set": m.feature_set,
                            "target": m.metadata["target"],
                            "category_feature_importance": importance[n],
                        }
                        for n, m in models.items()
                    }
                }
                if enabled:
                    evaluation["reproducibility"] = {
                        f"{n}_matches_phase5": m.metadata["model_sha256"]
                        == phase5[n].metadata.get("model_sha256")
                        for n, m in models.items()
                    }
                per_query[name] = {
                    loc: evaluate_configuration(config, valid[loc], simulated, models, enabled)
                    for loc in locales
                }
                tracker.log_params(
                    {
                        "configuration": name,
                        "use_metadata_categories": enabled,
                        "model_sha256.base": models["base"].metadata["model_sha256"],
                        "model_sha256.personalized": models["personalized"].metadata[
                            "model_sha256"
                        ],
                    }
                )
                tracker.log_metrics(_training_metrics(models, importance))
                log.info("%s: trained and evaluated (seed %s)", name, seed)
                for rep_seed in replicate_seeds:  # robustness: training variance only
                    rep_models = train_configuration(config, data, enabled, seed=rep_seed)
                    rep_rows = {
                        loc: evaluate_configuration(
                            config, valid[loc], simulated, rep_models, enabled
                        )
                        for loc in locales
                    }
                    replicates[rep_seed][name] = ndcg_by_scope(rep_rows) | {
                        "best_iteration": {
                            n: m.metadata["training"]["best_iteration"]
                            for n, m in rep_models.items()
                        }
                    }
                    log.info("%s: replicate seed %s evaluated", name, rep_seed)

        if replicate_seeds:
            primary = {name: ndcg_by_scope(per_query[name]) for name in CONFIGURATIONS}
            evaluation["seed_replicates"] = {
                "primary_seed": seed,
                "replicate_seeds": list(replicate_seeds),
                "note": (
                    "Same training data and parameters; only XGBoost's random state and the "
                    "early-stopping query split change. Nothing is selected from these runs."
                ),
                "best_iteration": {
                    s: {name: replicates[s][name]["best_iteration"] for name in CONFIGURATIONS}
                    for s in replicate_seeds
                },
                "summary": replicate_summary(
                    {seed: primary}
                    | {
                        s: {
                            name: {
                                k: v
                                for k, v in replicates[s][name].items()
                                if k != "best_iteration"
                            }
                            for name in CONFIGURATIONS
                        }
                        for s in replicate_seeds
                    }
                ),
            }
            tracker.log_metrics(_replicate_metrics(evaluation["seed_replicates"]["summary"]))

        for loc in locales:
            on_q, evaluated = per_query["categories_on"][loc]
            off_q, evaluated_off = per_query["categories_off"][loc]
            if evaluated != evaluated_off:
                raise RuntimeError(f"{loc}: configurations evaluated different queries")
            subsets: dict[str, list[int]] = {"all_queries": evaluated}
            if loc in config.experiments.metadata_enrichment.allowed_locales:
                labelled = set(evaluated)
                for subset, qids in query_subsets(valid[loc].cset).items():
                    subsets[subset] = [q for q in qids if q in labelled]
            evaluation["results"][loc] = compare_configurations(
                on_q, off_q, subsets, resamples=resamples, seed=seed
            )
        if len(locales) > 1:
            pooled_on, pooled_off, pooled_q = _pool(per_query, locales)
            evaluation["results"]["all"] = compare_configurations(
                pooled_on, pooled_off, {"all_queries": pooled_q}, resamples=resamples, seed=seed
            )
        tracker.log_metrics(_result_metrics(evaluation["results"]))

        evaluation["runtime"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
        }
        out = config.experiments.reports_dir
        json_path, md_path = out / "metadata_ablation.json", out / "metadata_ablation_report.md"
        write_json(evaluation, json_path)
        write_text(render_ablation_report(evaluation), md_path)
        for path in (json_path, md_path):
            tracker.log_artifact(path)
        tracker.log_dict(
            {
                "configurations": evaluation["configurations"],
                "category_features": list(CATEGORY_FEATURES),
                "metadata_enrichment": vars(config.experiments.metadata_enrichment),
                "ranking": {
                    "xgboost": config.ranking.xgboost,
                    "train_queries_per_locale": config.ranking.train_queries_per_locale,
                    "early_stopping_fraction": config.ranking.early_stopping_fraction,
                },
            },
            "experiment_config.json",
        )
        tracker.set_tags(
            {f"reproducibility.{k}": v for k, v in evaluation["reproducibility"].items()}
        )
    log.info("Done in %.0f s; reports in %s", time.perf_counter() - start, out)
    return 0


def _catalogue_coverage(config: Any) -> dict[str, int]:
    """Catalogue-level category coverage (us lookup; decision A3 title-consistent matches)."""
    overlap = pq.read_table(
        config.data.outputs.id_overlap,
        columns=["product_locale", "title_consistent"],
        filters=[("product_locale", "=", "us")],
    )
    return {
        "title_consistent_matches": int(sum(overlap["title_consistent"].to_pylist())),
        "products_with_category": len(load_product_categories(config, "us")),
    }


def _training_metrics(models: dict[str, Any], importance: dict[str, Any]) -> dict[str, Any]:
    return {
        n: {
            "best_iteration": m.metadata["training"]["best_iteration"],
            "early_stopping_ndcg_10": m.metadata["training"]["early_stopping_best_score"],
            "category_gain_share": importance[n]["total_share"],
        }
        for n, m in models.items()
    }


def _replicate_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        f"seed_replicates.{scope}.{system}": {
            k: s[k] for k in ("mean_on_minus_off", "min_on_minus_off", "max_on_minus_off")
        }
        for scope, systems in summary["scopes"].items()
        for system, s in systems.items()
    }


def _pool(per_query: dict[str, dict[str, Any]], locales: list[str]) -> tuple[Any, Any, list[int]]:
    pooled: dict[str, dict[str, dict[str, dict[int, dict]]]] = {}
    qids: list[int] = []
    for name in ("categories_on", "categories_off"):
        merged: dict[str, dict[str, dict[int, dict]]] = {}
        for loc in locales:
            rows, evaluated = per_query[name][loc]
            if name == "categories_on":
                qids += evaluated
            for label_set, systems in rows.items():
                for system, values in systems.items():
                    merged.setdefault(label_set, {}).setdefault(system, {}).update(values)
        pooled[name] = merged
    if len(set(qids)) != len(qids):
        raise RuntimeError("query ids repeat across locales")
    return pooled["categories_on"], pooled["categories_off"], qids


def _result_metrics(results: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scope, subsets in results.items():
        for subset, block in subsets.items():
            for label_set, r in block["label_sets"].items():
                prefix = f"{scope}.{subset}.{label_set}"
                for conf, systems in r["means"].items():
                    for system, m in systems.items():
                        out[f"{prefix}.{conf}.{system}"] = {
                            k: v for k, v in m.items() if k != "queries"
                        }
                for key, c in r["on_minus_off"].items():
                    out[f"{prefix}.on_minus_off.{key.replace(':', '.')}"] = {
                        k: c.get(k) for k in ("mean_diff", "ci95_low", "ci95_high")
                    }
    return out


if __name__ == "__main__":
    sys.exit(main())
