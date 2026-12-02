"""Evaluate BM25 retrieval on the validation split (never the official test split).

Usage (project root, virtual environment active; build indexes first)::

    python scripts/evaluate_bm25.py                 # main evaluation (all locales)
    python scripts/evaluate_bm25.py --ablations     # + tokenisation / field / filter ablations

Writes ``reports/retrieval/bm25_evaluation.json`` and ``reports/retrieval/bm25_report.md``.
Ablation indexes are built under ``models/bm25_ablations/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from typing import Any

from src.data.reporting import utc_timestamp, write_json, write_text
from src.retrieval.evaluation import evaluate_locale, load_judgements
from src.retrieval.index import build_index, inspect_index
from src.retrieval.report import render_report
from src.retrieval.search import BM25SearchEngine
from src.utils.config import AppConfig, get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

SPLIT = "validation"


def _with_retrieval(config: AppConfig, **changes: Any) -> AppConfig:
    return replace(config, retrieval=replace(config.retrieval, **changes))


def run_ablations(config: AppConfig, engine: BM25SearchEngine, data: tuple, log: Any) -> dict:
    """Tokenisation, field and filter ablations (each against the default)."""
    queries, labels, small = data
    gains = config.preprocessing.relevance_gains
    ablation_dir = config.paths.models_dir / "bm25_ablations"
    results: dict[str, Any] = {}

    def evaluate(cfg: AppConfig, locale: str) -> dict:
        alt = BM25SearchEngine(cfg, processor=engine.processor)
        report = evaluate_locale(alt, locale, queries, labels, small, gains)
        return {"metrics": report["metrics"], "index": inspect_index(cfg, locale)}

    # 1. Japanese tokenisation: whole script runs only (no bigrams).
    cfg = _with_retrieval(
        config,
        tokenization=replace(config.retrieval.tokenization, japanese_mode="runs"),
        index=replace(config.retrieval.index, dir=ablation_dir / "jp_runs_only"),
    )
    log.info("Ablation: Japanese runs-only tokenisation")
    build_index(cfg, "jp")
    results["jp_runs_only"] = {"locale": "jp", **evaluate(cfg, "jp")}

    # 2. Including product_description (es and jp; US skipped for build cost/memory).
    fields = (*config.retrieval.corpus.fields, "product_description")
    cfg = _with_retrieval(
        config,
        corpus=replace(config.retrieval.corpus, fields=fields),
        index=replace(config.retrieval.index, dir=ablation_dir / "with_description"),
    )
    for locale in ("es", "jp"):
        log.info("Ablation: with product_description (%s)", locale)
        build_index(cfg, locale)
        results[f"with_description_{locale}"] = {"locale": locale, **evaluate(cfg, locale)}

    # 3. Brand filter on (Phase 2 product-role brands), default index.
    cfg = _with_retrieval(config, search=replace(config.retrieval.search, apply_brand_filter=True))
    for locale in config.retrieval.locales:
        log.info("Ablation: brand filter (%s)", locale)
        results[f"brand_filter_{locale}"] = {"locale": locale, **evaluate(cfg, locale)}
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("evaluate_bm25")
    set_seed(config.project.random_seed)
    start = time.perf_counter()

    indexes = {loc: inspect_index(config, loc) for loc in config.retrieval.locales}
    bad = {loc: r["status"] for loc, r in indexes.items() if not r["status"].startswith("ok")}
    if bad:
        log.error("Indexes not ready: %s; run scripts/build_bm25_index.py build", bad)
        return 1

    data = load_judgements(config, SPLIT)
    engine = BM25SearchEngine(config)
    gains = config.preprocessing.relevance_gains
    locales: dict[str, Any] = {}
    for locale in config.retrieval.locales:
        log.info("Evaluating %s on the %s split ...", locale, SPLIT)
        locales[locale] = evaluate_locale(engine, locale, *data, gains)
    evaluation: dict[str, Any] = {
        "generated_at": utc_timestamp(),
        "split": SPLIT,
        "relevance_gains": gains,
        "config": {
            "bm25": vars(config.retrieval.bm25),
            "corpus": {
                "fields": list(config.retrieval.corpus.fields),
                "product_scope": config.retrieval.corpus.product_scope,
            },
            "tokenization": vars(config.retrieval.tokenization),
            "search": vars(config.retrieval.search),
        },
        "indexes": indexes,
        "locales": locales,
    }
    out = config.paths.reports_dir / "retrieval"

    def save() -> None:
        evaluation["runtime"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
        }
        write_json(json.loads(json.dumps(evaluation, default=str)), out / "bm25_evaluation.json")
        write_text(render_report(evaluation), out / "bm25_report.md")
        log.info("Reports written to %s (%.1f s)", out, evaluation["runtime"]["seconds"])

    save()  # main results are kept even if an ablation fails
    if args.ablations:
        evaluation["ablations"] = run_ablations(config, engine, data, log)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
