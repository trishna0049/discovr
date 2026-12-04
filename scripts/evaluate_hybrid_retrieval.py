"""Evaluate BM25 vs semantic vs hybrid (RRF) retrieval on the validation split.

Usage (project root, ``semantic`` extra installed; build BM25 and semantic indexes first)::

    python scripts/evaluate_hybrid_retrieval.py                     # all locales + ablations
    python scripts/evaluate_hybrid_retrieval.py --locale es --locale jp
    python scripts/evaluate_hybrid_retrieval.py --locale us --merge # add us to existing results
    python scripts/evaluate_hybrid_retrieval.py --no-ablations --latency-queries 0

Writes ``reports/retrieval/hybrid_evaluation.json`` and
``reports/retrieval/semantic_report.md``. Only the validation split is read; the
official test split is never loaded. Ablations (RRF k, semantic depth, query variants,
exact vs approximate index) are reported side by side; no setting is selected on
validation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from typing import Any

from src.data.reporting import utc_timestamp, write_json, write_text
from src.retrieval.evaluation import load_judgements
from src.retrieval.hybrid import HybridSearchEngine
from src.retrieval.hybrid_evaluation import RRF_KS, SEMANTIC_DEPTHS, evaluate_hybrid_locale
from src.retrieval.hybrid_report import render_semantic_report
from src.retrieval.index import inspect_index
from src.retrieval.semantic_index import inspect_semantic_index
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging
from src.utils.memory import peak_memory_mb
from src.utils.seed import set_seed

SPLIT = "validation"
# The ablation compares the published index with the other kind: an exact (flat)
# index is compared with fp16 scalar quantisation, an fp16 index with exact search.
ALT_INDEX = {"flat": "sq_fp16", "sq_fp16": "exact"}


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--locale", action="append", help="locale(s) to evaluate (default all)")
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--latency-queries", type=int, default=200)
    parser.add_argument(
        "--merge", action="store_true", help="keep other locales from the existing results file"
    )
    args = parser.parse_args(argv)
    config = get_config()
    setup_logging(config.logging)
    log = get_logger("evaluate_hybrid_retrieval")
    set_seed(config.project.random_seed)
    start = time.perf_counter()
    locales = args.locale if isinstance(args.locale, list) else list(config.retrieval.locales)

    semantic_indexes = {loc: inspect_semantic_index(config, loc) for loc in locales}
    bm25_indexes = {loc: inspect_index(config, loc) for loc in locales}
    bad = {
        f"{kind}:{loc}": r["status"]
        for kind, reports in (("semantic", semantic_indexes), ("bm25", bm25_indexes))
        for loc, r in reports.items()
        if not r["status"].startswith("ok")
    }
    if bad:
        log.error("Indexes not ready: %s", bad)
        return 1

    out = config.paths.reports_dir / "retrieval"
    json_path = out / "hybrid_evaluation.json"
    evaluation: dict[str, Any] = {}
    if args.merge and json_path.is_file():
        evaluation = json.loads(json_path.read_text(encoding="utf-8"))
    evaluation.update(
        {
            "generated_at": utc_timestamp(),
            "split": SPLIT,
            "relevance_gains": config.preprocessing.relevance_gains,
            "config": {
                "embedding": vars(config.embedding),
                "semantic": vars(config.semantic),
                "hybrid": vars(config.hybrid),
                "bm25_search": vars(config.retrieval.search),
                "corpus_fields": list(config.retrieval.corpus.fields),
                "ablations": None
                if args.no_ablations
                else {
                    "rrf_k": list(RRF_KS),
                    "semantic_depth": list(SEMANTIC_DEPTHS),
                    "alt_index": ALT_INDEX,
                },
                "latency_queries": args.latency_queries,
            },
        }
    )
    evaluation.setdefault("semantic_indexes", {}).update(semantic_indexes)
    evaluation.setdefault("bm25_indexes", {}).update(
        {loc: {k: v for k, v in r.items() if k != "manifest"} for loc, r in bm25_indexes.items()}
    )
    evaluation.setdefault("locales", {})

    queries, labels, small = load_judgements(config, SPLIT)
    engine = HybridSearchEngine(config)
    gains = config.preprocessing.relevance_gains
    for locale in locales:
        log.info("Evaluating %s on the %s split ...", locale, SPLIT)
        index_type = semantic_indexes[locale]["manifest"]["index"]["type"]
        t0 = time.perf_counter()
        result = evaluate_hybrid_locale(
            engine,
            locale,
            queries,
            labels,
            small,
            gains,
            ablations=not args.no_ablations,
            alt_index=None if args.no_ablations else ALT_INDEX[index_type],
            latency_queries=args.latency_queries,
            seed=config.project.random_seed,
            progress=log.info,
        )
        result["index_type"] = index_type
        result["seconds"] = round(time.perf_counter() - t0, 1)
        evaluation["locales"][locale] = result
        engine.bm25._indexes.clear()  # free this locale before loading the next one
        engine.semantic._indexes.clear()
        gc.collect()
        evaluation["runtime"] = {
            "seconds_this_run": round(time.perf_counter() - start, 1),
            "process_peak_memory_mb": round(peak_memory_mb() or 0),
        }
        write_json(json.loads(json.dumps(evaluation, default=str)), json_path)
        write_text(render_semantic_report(evaluation), out / "semantic_report.md")
        log.info("%s done in %.1f s; reports written to %s", locale, result["seconds"], out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
