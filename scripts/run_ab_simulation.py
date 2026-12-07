"""Offline A/B test simulation over the existing ranking systems (Phase 7).

Usage (project root; after the Phase 5 scripts have produced the cached candidates,
the models and the simulated interactions)::

    python scripts/run_ab_simulation.py
    python scripts/run_ab_simulation.py --experiment rrf-vs-xgb-base --locale es
    python scripts/run_ab_simulation.py --no-mlflow

For every locale: load the cached validation candidates (never retrieves), score them
with the saved Phase 5 models, compute per-query metrics of every system on the real
ESCI labels and on the SIMULATED preference target, then for every experiment in
``experiments.ab_simulation``: assign units (simulated users by default) to arms
deterministically, measure each arm on its own sessions, and compare arms with the
control (unit-level bootstrap) next to the paired all-session reference.

Writes ``reports/experiments/ab_simulation.json``, ``ab_simulation_report.md`` and
``ab_assignment.csv``, and logs parameters, metrics and these files to the local MLflow
store. This is an offline simulation, not an online A/B test; the official test split
is never read and no interaction is generated.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import pandas as pd

from src.data.reporting import utc_timestamp, write_json, write_text
from src.evaluation.ab_simulation import (
    NOT_ONLINE_NOTICE,
    assignment_rows,
    experiment_metrics,
    session_units,
    simulate_experiment,
)
from src.evaluation.inputs import EVALUATION_SPLIT, load_locale_inputs, load_simulated_data
from src.evaluation.report import render_ab_report
from src.experiments.tracking import ExperimentTracker, reproducibility_tags
from src.personalization.simulation import SYNTHETIC_NOTICE
from src.ranking.candidates import metadata_categories_enabled
from src.ranking.evaluation import per_query_metrics, score_systems
from src.ranking.model import (
    METADATA_CATEGORIES_KEY,
    RankerModel,
    check_metadata_categories,
    trained_with_metadata_categories,
)
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

MODEL_KEYS = ("feature_set", "target", "model_sha256")


def main(argv: list[str] | None = None) -> int:
    """Run the configured A/B simulations and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", action="append", help="run only these experiments")
    parser.add_argument("--locale", action="append", help="only these locales")
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    args = parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("run_ab_simulation")
    seed = config.project.random_seed
    set_seed(seed)
    start = time.perf_counter()
    ab = config.experiments.ab_simulation
    known = {e.name for e in ab.experiments}
    unknown = sorted(set(args.experiment or ()) - known)
    if unknown:
        parser.error(f"unknown experiments {unknown}; configured: {sorted(known)}")
    experiments = [e for e in ab.experiments if not args.experiment or e.name in args.experiment]
    locales = args.locale or list(config.retrieval.locales)
    resamples = config.experiments.bootstrap_resamples

    base = RankerModel.load(config.ranking.dir / "base")
    pers = RankerModel.load(config.ranking.dir / "personalized")
    for model in (base, pers):  # never score a model with inputs it was not trained on
        check_metadata_categories(model, metadata_categories_enabled(config))
    simulated = load_simulated_data(config)
    tracker = ExperimentTracker(
        config.mlflow,
        "ab-simulation",
        enabled=config.mlflow.enabled and not args.no_mlflow,
        tags=reproducibility_tags(config.config_path, config.paths.project_root),
    )
    out_dir = config.experiments.reports_dir
    evaluation: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "split": EVALUATION_SPLIT,
        "notice": NOT_ONLINE_NOTICE,
        "synthetic_notice": SYNTHETIC_NOTICE,
        "relevance_gains": config.preprocessing.relevance_gains,
        "candidate_depth": config.hybrid.output_depth,
        "assignment": {
            "seed": ab.seed,
            "unit": ab.unit,
            "bootstrap_resamples": resamples,
            "bootstrap_seed": seed,
            "between_arm_interval": (
                "bootstrap resampling simulated users within each arm (cluster bootstrap)"
                if ab.unit == "user"
                else "bootstrap resampling sessions within each arm"
            ),
        },
        "models": {
            name: {k: m.metadata.get(k) for k in MODEL_KEYS}
            | {
                METADATA_CATEGORIES_KEY: trained_with_metadata_categories(m.metadata),
                "best_iteration": m.metadata["training"]["best_iteration"],
            }
            for name, m in (("base", base), ("personalized", pers))
        },
        "data": {},
        "experiments": {},
    }

    with tracker.run(f"ab-simulation {evaluation['generated_at']}"):
        tracker.log_params(
            {
                "split": EVALUATION_SPLIT,
                "locales": locales,
                "unit": ab.unit,
                "assignment_seed": ab.seed,
                "bootstrap_seed": seed,
                "bootstrap_resamples": resamples,
                "candidate_depth": config.hybrid.output_depth,
                "experiments": [e.name for e in experiments],
                "metadata_categories": metadata_categories_enabled(config),
                "min_history_interactions": config.personalization.min_history_interactions,
                "model_sha256.base": base.metadata.get("model_sha256"),
                "model_sha256.personalized": pers.metadata.get("model_sha256"),
            }
        )
        per_locale: dict[str, dict[str, Any]] = {}
        for locale in locales:
            inputs = load_locale_inputs(
                config, EVALUATION_SPLIT, locale, simulated.latent, progress=log.info
            )
            scored = score_systems(
                config, inputs.cset, inputs.sessions, simulated.profiles, base, pers
            )
            per_query, evaluated = per_query_metrics(
                config,
                inputs.cset,
                inputs.labels,
                inputs.sessions,
                simulated.latent_brands,
                inputs.product_brands,
                scored.orders,
                metric_fn=experiment_metrics,
            )
            units = session_units(inputs.sessions, ab.unit, locale)
            per_locale[locale] = {
                "per_query": per_query,
                "evaluated": evaluated,
                "units": units,
            }
            evaluation["data"][locale] = {
                "queries": len(inputs.cset.queries),
                "evaluated_queries": len(evaluated),
                "candidates": len(inputs.cset.candidates),
                "users": len({inputs.sessions[q] for q in evaluated if inputs.sessions.get(q)}),
            }
            log.info("%s: %s", locale, evaluation["data"][locale])
        scopes = dict(per_locale)
        if len(per_locale) > 1:
            scopes["all"] = _pooled(per_locale)
        query_locale = {q: loc for loc, d in per_locale.items() for q in d["evaluated"]}

        assignment: list[dict[str, Any]] = []
        for exp in experiments:
            results = {
                scope: simulate_experiment(
                    exp,
                    seed=ab.seed,
                    per_query=d["per_query"],
                    query_units=d["units"],
                    evaluated=d["evaluated"],
                    resamples=resamples,
                    bootstrap_seed=seed,
                )
                for scope, d in scopes.items()
            }
            evaluation["experiments"][exp.name] = {
                "config": {
                    "control": exp.control,
                    "allocation": [list(a) for a in exp.allocation],
                },
                "results": results,
            }
            all_units = (
                scopes["all"]["units"] if "all" in scopes else per_locale[locales[0]]["units"]
            )
            assignment += assignment_rows(
                exp, ab.seed, all_units, query_locale, sorted(query_locale)
            )
            with tracker.run(exp.name, nested=True, tags={"experiment": exp.name}):
                tracker.log_params(
                    {
                        "experiment": exp.name,
                        "control": exp.control,
                        "allocation": {v: round(s, 6) for v, s in exp.allocation},
                        "unit": ab.unit,
                        "assignment_seed": ab.seed,
                    }
                )
                tracker.log_metrics(_tracked_metrics(results))
            log.info("experiment %s done", exp.name)

        evaluation["runtime"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
        }
        json_path = out_dir / "ab_simulation.json"
        md_path = out_dir / "ab_simulation_report.md"
        csv_path = out_dir / "ab_assignment.csv"
        write_json(evaluation, json_path)
        write_text(render_ab_report(evaluation), md_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(assignment).to_csv(csv_path, index=False, lineterminator="\n")
        for path in (json_path, md_path, csv_path):
            tracker.log_artifact(path)
        tracker.log_dict(
            {
                "ab_simulation": {
                    "seed": ab.seed,
                    "unit": ab.unit,
                    "experiments": [
                        {"name": e.name, "control": e.control, "allocation": e.allocation}
                        for e in ab.experiments
                    ],
                },
                "bootstrap_resamples": resamples,
                "personalization": {k: str(v) for k, v in vars(config.personalization).items()},
                "hybrid": vars(config.hybrid),
            },
            "experiment_config.json",
        )
        tracker.log_metrics({"runtime_seconds": evaluation["runtime"]["seconds"]})
    log.info("Reports written to %s in %.0f s", out_dir, time.perf_counter() - start)
    return 0


def _pooled(per_locale: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """All locales together (query ids are unique across locales)."""
    per_query: dict[str, dict[str, dict[int, dict]]] = {}
    evaluated: list[int] = []
    units: dict[int, str] = {}
    for d in per_locale.values():
        overlap = set(units) & set(d["units"])
        if overlap:
            raise RuntimeError(f"query ids repeat across locales: {sorted(overlap)[:5]}")
        evaluated += d["evaluated"]
        units.update(d["units"])
        for label_set, systems in d["per_query"].items():
            for system, rows in systems.items():
                per_query.setdefault(label_set, {}).setdefault(system, {}).update(rows)
    return {"per_query": per_query, "evaluated": evaluated, "units": units}


def _tracked_metrics(results: dict[str, Any]) -> dict[str, Any]:
    """Arm means, between-arm and paired differences per scope and label set."""
    out: dict[str, Any] = {}
    for scope, r in results.items():
        for label_set, block in r["label_sets"].items():
            prefix = f"{scope}.{label_set}"
            for arm, m in block["arms"].items():
                out[f"{prefix}.arm.{arm}"] = {k: v for k, v in m.items() if k != "sessions"}
            for kind in ("between_arm_differences", "paired_reference"):
                for comp, per_metric in block[kind].items():
                    for metric, c in per_metric.items():
                        out[f"{prefix}.{kind}.{comp}.{metric}"] = {
                            k: c.get(k) for k in ("mean_diff", "ci95_low", "ci95_high")
                        }
        chk = r["assignment"]["allocation_check"]
        out[f"{scope}.allocation.chi2"] = chk["chi2"]
        out[f"{scope}.allocation.p_value"] = chk["p_value"]
    return out


if __name__ == "__main__":
    sys.exit(main())
