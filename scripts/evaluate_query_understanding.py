"""Evaluate the Phase 2 query-understanding engine.

Usage (project root, virtual environment active)::

    python scripts/evaluate_query_understanding.py

Uses hand-labelled controlled cases and the *validation* split only (the
official test split is never read). Writes ``reports/query/evaluation_results.json``
and ``reports/query/query_understanding_report.md``.
"""

from __future__ import annotations

import sys
import time

from src.data.reporting import utc_timestamp, write_json, write_text
from src.query.evaluation import (
    brand_silver,
    category_silver,
    coverage,
    evaluate_controlled,
    example_outputs,
    load_validation_queries,
    process_all,
    review_samples,
    typo_perturbation,
)
from src.query.processor import QueryProcessor
from src.query.report import render_report
from src.query.vocabulary import load_or_build_vocabulary
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed


def main() -> int:
    """Run the evaluation and write the reports."""
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("evaluate_query_understanding")
    seed = config.project.random_seed
    set_seed(seed)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    vocab = load_or_build_vocabulary(config)
    timings["vocabulary_load_or_build_seconds"] = round(time.perf_counter() - t0, 2)
    processor = QueryProcessor(config.query, vocab)

    t0 = time.perf_counter()
    controlled = evaluate_controlled(processor)
    timings["controlled_cases_seconds"] = round(time.perf_counter() - t0, 2)
    log.info("Controlled cases: %s", controlled["summary"])

    queries = load_validation_queries(config)
    log.info("Processing %s validation queries ...", f"{len(queries):,}")
    # Warm the lazily built per-locale components so timing reflects steady state.
    for locale in sorted(queries["locale"].unique()):
        processor.process("warm up", locale)
    results, elapsed = process_all(processor, queries)
    timings["validation_processing_seconds"] = round(elapsed, 2)
    timings["mean_ms_per_query"] = round(1000 * elapsed / max(len(queries), 1), 3)

    evaluation = {
        "generated_at": utc_timestamp(),
        "vocabulary": {"fingerprint": vocab.fingerprint, "stats": vocab.stats},
        "controlled": controlled,
        "validation_queries": {
            "total": len(queries),
            "small_version_subset": int(queries["small"].sum()),
            "by_locale": queries["locale"].value_counts().sort_index().to_dict(),
        },
        "coverage": coverage(results, queries),
        "brand_silver": brand_silver(config, results, queries),
        "category_silver": category_silver(config, results, queries),
        "typo_perturbation": typo_perturbation(processor, queries, seed),
        "review": review_samples(results, queries, seed),
        "examples": example_outputs(results, queries, seed),
        "runtime": timings,
    }
    evaluation["runtime"]["peak_memory_mb"] = round(peak_memory_mb() or 0)

    out_dir = config.paths.reports_dir / "query"
    write_json(evaluation, out_dir / "evaluation_results.json")
    write_text(render_report(evaluation, config), out_dir / "query_understanding_report.md")
    log.info("Reports written to %s (runtime %s)", out_dir, evaluation["runtime"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
