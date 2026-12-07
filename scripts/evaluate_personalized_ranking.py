"""Evaluate hybrid RRF vs XGBRanker (base / personalised) on the validation split.

Usage (project root; after generate_interactions.py and train_ranker.py)::

    python scripts/evaluate_personalized_ranking.py
    python scripts/evaluate_personalized_ranking.py --locale es

For every locale: retrieve (or reuse cached, chunked) Phase 4 hybrid candidates of all
validation queries, pair each query with a SIMULATED user, score the identical candidate
set with every system, and report NDCG@10, MRR@10, Recall@10 and Hit rate@10 on the
real ESCI labels and, separately, on the simulated preference target; per user-history
segment; paired bootstrap intervals; a new-product check; and re-ranking latency.
Writes ``reports/ranking/ranking_evaluation.json`` and
``reports/ranking/personalization_report.md``. The official test split is never read
(``check_split`` refuses it) and no setting is chosen on these results.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from typing import Any

from src.data.reporting import utc_timestamp, write_json, write_text
from src.personalization.profiles import InteractionProfiles
from src.personalization.simulation import (
    SYNTHETIC_NOTICE,
    latent_brand_map,
    load_interactions,
    load_latent_preferences,
    read_manifest,
)
from src.ranking.candidates import (
    load_labels,
    load_or_build_candidates,
    metadata_categories_enabled,
    split_queries,
)
from src.ranking.datasets import product_brand_lookup, sessions_for
from src.ranking.evaluation import evaluate_locale, reranking_latency
from src.ranking.model import (
    METADATA_CATEGORIES_KEY,
    RankerModel,
    check_metadata_categories,
    trained_with_metadata_categories,
)
from src.ranking.report import render_personalization_report
from src.retrieval.hybrid import HybridSearchEngine
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

SPLIT = "validation"
MODEL_KEYS = (
    "feature_set",
    "target",
    "params",
    "training",
    "training_data",
    "feature_importance_gain",
    "feature_names",
    "trained_at",
    "model_sha256",
)


def main(argv: list[str] | None = None) -> int:
    """Evaluate every locale and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--locale", action="append")
    args = parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("evaluate_personalized_ranking")
    seed = config.project.random_seed
    set_seed(seed)
    start = time.perf_counter()
    locales = args.locale or list(config.retrieval.locales)
    pdir = config.personalization.interactions_dir
    _, interactions = load_interactions(pdir)
    latent = load_latent_preferences(pdir)
    latent_brands = latent_brand_map(latent)
    profiles = InteractionProfiles(interactions)
    base = RankerModel.load(config.ranking.dir / "base")
    pers = RankerModel.load(config.ranking.dir / "personalized")
    categories_on = metadata_categories_enabled(config)
    for model in (base, pers):  # never score a model with inputs it was not trained on
        check_metadata_categories(model, categories_on)
    engine = HybridSearchEngine(config)
    evaluation: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "split": SPLIT,
        "notice": SYNTHETIC_NOTICE,
        "relevance_gains": config.preprocessing.relevance_gains,
        "candidate_depth": config.hybrid.output_depth,
        METADATA_CATEGORIES_KEY: categories_on,
        "personalization": {
            k: str(v) if k == "interactions_dir" else v
            for k, v in vars(config.personalization).items()
        },
        "interactions": read_manifest(pdir).get("summary"),
        "models": {
            name: {k: m.metadata.get(k) for k in MODEL_KEYS}
            | {METADATA_CATEGORIES_KEY: trained_with_metadata_categories(m.metadata)}
            for name, m in (("base", base), ("personalized", pers))
        },
        "locales": {},
    }
    out = config.paths.reports_dir / "ranking"
    for locale in locales:
        queries = split_queries(config, SPLIT, locale)
        cset = load_or_build_candidates(engine, SPLIT, locale, queries, progress=log.info)
        labels = load_labels(config, SPLIT, locale, cset.queries["query_id"])
        sessions = sessions_for(config, cset, latent)
        judged = {p for v in labels.values() for p in v}
        brands = product_brand_lookup(config, locale, judged | set(cset.candidates["product_id"]))
        result = evaluate_locale(
            config,
            cset,
            labels,
            sessions,
            latent_brands,
            brands,
            profiles,
            base,
            pers,
            progress=log.info,
        )
        result["reranking_latency"] = reranking_latency(
            cset,
            sessions,
            profiles,
            {"base": base, "personalized": pers},
            config.ranking.evaluation.latency_queries,
            seed,
        )
        evaluation["locales"][locale] = result
        engine.bm25._indexes.clear()
        engine.semantic._indexes.clear()
        gc.collect()
        evaluation["runtime"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
        }
        write_json(evaluation, out / "ranking_evaluation.json")
        write_text(render_personalization_report(evaluation), out / "personalization_report.md")
        log.info("%s done; reports written to %s", locale, out)
    log.info("Done in %.0f s", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
